#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Frame-state unpack helpers adapted from the "others" observation pipeline to the 61.1.3
dict protocol.
"""

from typing import List

from agent_ppo.conf.conf import Config


def _get(mapping, *keys, default=None):
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            return mapping[key]
    return default


def _camp_to_index(camp, zero_based=False):
    if isinstance(camp, str):
        if camp == "PLAYERCAMP_MID":
            return -1
        if camp.startswith("PLAYERCAMP_"):
            return int(camp[-1]) - 1
    if isinstance(camp, int):
        if camp in (1, 2):
            return camp - 1
        if camp == 0:
            return -1
    return -1


def _frame_uses_zero_based_camps(frame):
    return False


def _player_camp_from_heroes(frame, player_id, zero_based_camps):
    for hero in frame.get("hero_states", []):
        if hero.get("player_id") == player_id or hero.get("runtime_id") == player_id:
            camp = _camp_to_index(hero.get("camp"), zero_based_camps)
            if camp in (0, 1):
                return camp
    return None


def _slot_type_to_name(slot_type):
    if isinstance(slot_type, str):
        return slot_type
    if isinstance(slot_type, int):
        if 0 <= slot_type <= 7:
            return f"SLOT_SKILL_{slot_type}"
        return "SLOT_SKILL_VALID"
    return "SLOT_SKILL_VALID"


def _position(position_dict, inverse=False):
    if position_dict is None:
        return [Info.UNSEEN_PADDING, Info.UNSEEN_PADDING]
    sign = -1 if inverse else 1
    x = _get(position_dict, "x", default=Info.UNSEEN_PADDING)
    z = _get(position_dict, "z", default=Info.UNSEEN_PADDING)
    x = Info.UNSEEN_PADDING if x == Info.UNSEEN_PADDING else sign * x
    z = Info.UNSEEN_PADDING if z == Info.UNSEEN_PADDING else sign * z
    return [x, z]


def _sub_type_equals(value, numeric, text):
    return value == numeric or value == text


class Info:
    UNSEEN_PADDING = 100000

    def __init__(self, observation, reverse_camp1=True):
        self.observation = observation
        self.reverse_camp1 = reverse_camp1
        self.id2type = {}
        self.update(observation)

    def update(self, observation):
        self.player_id = observation["player_id"]
        self.frame_state = frame = observation["frame_state"]
        self.frame_camps_zero_based = _frame_uses_zero_based_camps(frame)
        player_frame_camp = _player_camp_from_heroes(frame, self.player_id, self.frame_camps_zero_based)
        if player_frame_camp is not None:
            self.player_camp = player_frame_camp
        elif "player_camp" in observation:
            self.player_camp = _camp_to_index(observation["player_camp"], zero_based=False)
        else:
            self.player_camp = _camp_to_index(_get(observation, "camp", default=1), self.frame_camps_zero_based)
        self.inverse_position = self.player_camp == 1 and self.reverse_camp1
        self.game_id = observation.get("env_id", "")
        self.legal_action = observation["legal_action"]
        self.legal_actions = []
        self.sub_action_mask = observation["sub_action_mask"]

        self.n_frame = _get(frame, "frame_no", "frameNo", default=0)
        self.map_state = frame.get("map_state", 0)

        hero_states = frame.get("hero_states", [])
        self.hero_our = HeroInfo(
            hero_states, self.player_id, self.player_camp, self.inverse_position, self.frame_camps_zero_based
        )
        self.hero_enemy = HeroInfo(
            hero_states, None, 1 - self.player_camp, self.inverse_position, self.frame_camps_zero_based
        )
        for hero in [self.hero_our, self.hero_enemy]:
            self.id2type[hero.info.id] = "hero"

        npc_states = frame.get("npc_states", [])
        self.organ_our = OrganInfo(npc_states, self.player_camp, self.inverse_position, self.frame_camps_zero_based)
        self.organ_enemy = OrganInfo(
            npc_states, 1 - self.player_camp, self.inverse_position, self.frame_camps_zero_based
        )
        for organ in [self.organ_our, self.organ_enemy]:
            for actor in [organ.sub_tower, organ.crystal, organ.spring]:
                if actor is not None:
                    self.id2type[actor.id] = "organ"

        self.soldiers_our = SoldierInfo(npc_states, self.player_camp, self.inverse_position, self.frame_camps_zero_based)
        self.soldiers_enemy = SoldierInfo(
            npc_states, 1 - self.player_camp, self.inverse_position, self.frame_camps_zero_based
        )
        for soldiers in [self.soldiers_our, self.soldiers_enemy]:
            for soldier in soldiers.merge:
                self.id2type[soldier.id] = "soldier"

        self.river_crab = None
        for npc in npc_states:
            if _get(npc, "config_id", "configId", default=0) == 6827:
                self.river_crab = ActorInfo(npc, self.inverse_position, self.frame_camps_zero_based)
                self.id2type[self.river_crab.id] = "river_crab"
                break

        cakes = frame.get("cakes", [])
        self.cake_our = CakeInfo(cakes, self.player_camp, self.inverse_position)
        self.cake_enemy = CakeInfo(cakes, 1 - self.player_camp, self.inverse_position)
        if self.cake_our.position is None:
            self.cake_our = None
        if self.cake_enemy.position is None:
            self.cake_enemy = None

        bullets = frame.get("bullets", [])
        self.bullets_our = BulletsInfo(
            bullets, self.player_camp, self.id2type, self.inverse_position, self.frame_camps_zero_based
        )
        self.bullets_enemy = BulletsInfo(
            bullets, 1 - self.player_camp, self.id2type, self.inverse_position, self.frame_camps_zero_based
        )

        self.deads = DeadsInfo(_get(frame.get("frame_action", {}), "dead_action", default=[]), self.frame_camps_zero_based)


class HeroInfo:
    def __init__(self, hero_states, player_id, camp, inverse_position, zero_based_camps=False):
        self.hero_state = None
        if player_id is not None:
            for hero in hero_states:
                if hero.get("player_id") == player_id or hero.get("runtime_id") == player_id:
                    self.hero_state = hero
                    break
        if self.hero_state is None:
            for hero in hero_states:
                if _camp_to_index(hero.get("camp"), zero_based_camps) == camp:
                    self.hero_state = hero
                    break
        if self.hero_state is None:
            raise ValueError("hero state not found for observation")

        s = self.hero_state
        self.player_id = s["player_id"]
        self.info = ActorInfo(s, inverse_position, zero_based_camps)
        self.skill = SkillInfo(s.get("skill_state", {}))
        self.level = _get(s, "level", default=1)
        self.exp = _get(s, "exp", default=0)
        self.money = _get(s, "money", default=0)
        self.money_total = _get(s, "moneyCnt", "money_cnt", default=self.money)
        self.revive_time = _get(s, "revive_time", default=0)
        self.kda = [
            _get(s, "killCnt", "kill_cnt", default=0),
            _get(s, "deadCnt", "dead_cnt", default=0),
            _get(s, "assistCnt", "assist_cnt", default=0),
        ]
        self.hurt_total = _get(s, "totalHurt", "total_hurt", default=0)
        self.hurt_hero_total = _get(s, "totalHurtToHero", "total_hurt_to_hero", default=0)
        self.be_hurt_total = _get(s, "totalBeHurtByHero", "total_be_hurt_by_hero", default=0)
        self.flag_in_grass = bool(_get(s, "isInGrass", "is_in_grass", default=False))
        self.flag_buy_equip = bool(_get(s, "canBuyEquip", default=False))
        self.passive_skill = s.get("passive_skill", [])


class ActorInfo:
    def __init__(self, actor_state, inverse_position, zero_based_camps=False):
        s = actor_state
        self.config_id = _get(s, "config_id", "configId", default=0)
        self.id = _get(s, "runtime_id", default=0)
        self.type = [_get(s, "actor_type", default=""), _get(s, "sub_type", default="")]
        self.camp = _camp_to_index(_get(s, "camp", default=1), zero_based_camps)
        self.behave = _get(s, "behav_mode", "behave", default="")
        self.position = _position(_get(s, "location", default={}), inverse_position)
        self.forward = _position(_get(s, "forward", default={}), inverse_position)
        self.hp = _get(s, "hp", default=0)
        self.hp_max = max(_get(s, "max_hp", default=1), 1)
        self.ep = _get(s, "ep", default=0)
        self.ep_max = max(_get(s, "max_ep", default=1), 1)
        self.hp_recover = _get(s, "hp_recover", default=0)
        self.ep_recover = _get(s, "ep_recover", default=0)
        self.attack_range = _get(s, "attack_range", "attackRange", default=0)
        self.attack_target = _get(s, "attack_target", "attackTarget", default=0)
        self.kill_bonus = _get(s, "kill_income", default=0)
        self.hit_target_infos = [HitTargetInfo(x) for x in s.get("hit_target_info", [])]
        self.sight_range = _get(s, "sight_area", default=0)
        camp_visible = _get(s, "camp_visible", default=[]) or []
        self.camp_visible = [bool(camp_visible[i]) if i < len(camp_visible) else False for i in range(2)]
        self.buff_state = s.get("buff_state", {})
        self.buff = BuffInfo(self.buff_state)


class SkillInfo:
    def __init__(self, skill_state):
        slots = skill_state.get("slot_states", [])
        slot_map = {}
        for slot in slots:
            slot_name = _slot_type_to_name(_get(slot, "slot_type", "slotType", default="SLOT_SKILL_VALID"))
            slot_map[slot_name] = slot

        self.normal_attack = SlotInfo(slot_map.get("SLOT_SKILL_0", {}))
        self.first = SlotInfo(slot_map.get("SLOT_SKILL_1", {}))
        self.second = SlotInfo(slot_map.get("SLOT_SKILL_2", {}))
        self.thrid = SlotInfo(slot_map.get("SLOT_SKILL_3", {}))
        self.recover = SlotInfo(slot_map.get("SLOT_SKILL_5", {}))
        self.flash = SlotInfo(slot_map.get("SLOT_SKILL_6", {}))
        self.back = SlotInfo(slot_map.get("SLOT_SKILL_7", {}))


class SlotInfo:
    def __init__(self, slot_state):
        s = slot_state
        self.config_id = _get(s, "configId", "config_id", default=0)
        self.slot_type = _slot_type_to_name(_get(s, "slot_type", "slotType", default="SLOT_SKILL_VALID"))
        self.level = _get(s, "level", default=0)
        self.usable = bool(_get(s, "usable", default=False))
        self.cd = _get(s, "cooldown", default=0)
        self.cd_max = max(_get(s, "cooldown_max", default=1), 1)
        self.count = _get(s, "usedTimes", "used_times", default=0)
        self.hit_hero_count = _get(s, "hitHeroTimes", "hit_hero_times", default=0)
        self.flag_used = _get(s, "succUsedInFrame", "succ_used_in_frame", default=0)


class OrganInfo:
    def __init__(self, npc_states, camp, inverse_position, zero_based_camps=False):
        self.sub_tower = None
        self.crystal = None
        self.spring = None
        for npc in npc_states:
            if _camp_to_index(npc.get("camp"), zero_based_camps) != camp:
                continue
            actor_type = npc.get("actor_type")
            if actor_type not in ("ACTOR_ORGAN", 2, "ACTOR_TYPE_ORGAN"):
                continue
            sub_type = npc.get("sub_type")
            if _sub_type_equals(sub_type, 21, "ACTOR_SUB_TOWER"):
                self.sub_tower = ActorInfo(npc, inverse_position, zero_based_camps)
            elif _sub_type_equals(sub_type, 24, "ACTOR_SUB_CRYSTAL"):
                self.crystal = ActorInfo(npc, inverse_position, zero_based_camps)
            elif _sub_type_equals(sub_type, 22, "ACTOR_SUB_TOWER_SPRING"):
                self.spring = ActorInfo(npc, inverse_position, zero_based_camps)


class SoldierInfo:
    def __init__(self, npc_states, camp, inverse_position, zero_based_camps=False):
        self.close: List[ActorInfo] = []
        self.remote: List[ActorInfo] = []
        self.car: List[ActorInfo] = []
        self.merge: List[ActorInfo] = []
        for npc in npc_states:
            if _camp_to_index(npc.get("camp"), zero_based_camps) != camp:
                continue
            if not _sub_type_equals(npc.get("sub_type"), 9, "ACTOR_SUB_SOLDIER"):
                continue
            actor = ActorInfo(npc, inverse_position, zero_based_camps)
            if actor.config_id in [6801, 6804]:
                self.close.append(actor)
            elif actor.config_id in [6800, 6803]:
                self.remote.append(actor)
            elif actor.config_id in [6802, 6805]:
                self.car.append(actor)
        for group in [self.close, self.remote, self.car]:
            self.merge.extend(group)


class CakeInfo:
    def __init__(self, cakes, camp, inverse_position):
        self.position = None
        self.camp = None
        for cake in cakes:
            location = _get(cake.get("collider", {}), "location", default=None)
            if location is None:
                continue
            cake_camp = int(_get(location, "x", default=0) > 0)
            if cake_camp == camp:
                self.position = _position(location, inverse_position)
                self.camp = camp
                break


class BulletsInfo:
    def __init__(self, bullets, camp, id2type, inverse_position, zero_based_camps=False):
        self.soldier: List[BulletInfo] = []
        self.hero: List[BulletInfo] = []
        self.organ: List[BulletInfo] = []
        self.merge: List[BulletInfo] = []
        for bullet in bullets:
            if _camp_to_index(bullet.get("camp"), zero_based_camps) != camp:
                continue
            source = _get(bullet, "source_actor", default=0)
            if source not in id2type:
                continue
            bullet_info = BulletInfo(bullet, id2type[source], inverse_position, zero_based_camps)
            if bullet_info.type == "soldier":
                self.soldier.append(bullet_info)
            elif bullet_info.type == "hero":
                self.hero.append(bullet_info)
            elif bullet_info.type == "organ":
                self.organ.append(bullet_info)
        for group in [self.soldier, self.hero, self.organ]:
            self.merge.extend(group)


class BulletInfo:
    def __init__(self, bullet, source_type, inverse_position, zero_based_camps=False):
        self.id = _get(bullet, "runtime_id", default=0)
        self.source_id = _get(bullet, "source_actor", default=0)
        self.camp = _camp_to_index(_get(bullet, "camp", default=1), zero_based_camps)
        self.slot_type = _slot_type_to_name(_get(bullet, "slot_type", "slotType", default="SLOT_SKILL_VALID"))
        self.skill_id = _get(bullet, "skill_id", "skillID", default=0)
        self.position = _position(_get(bullet, "location", default={}), inverse_position)
        self.type = source_type


class DeadsInfo:
    def __init__(self, deads, zero_based_camps=False):
        self.merge = [DeadInfo(dead, zero_based_camps) for dead in deads]


class DeadInfo:
    def __init__(self, dead, zero_based_camps=False):
        self.death = ActionActorInfo(dead["death"], zero_based_camps)
        self.killer = ActionActorInfo(dead["killer"], zero_based_camps)


class ActionActorInfo:
    def __init__(self, info, zero_based_camps=False):
        self.config_id = _get(info, "config_id", default=0)
        self.id = _get(info, "runtime_id", default=0)
        self.type = [_get(info, "actor_type", default=""), _get(info, "sub_type", default="")]
        self.camp = _camp_to_index(_get(info, "camp", default=1), zero_based_camps)


class BuffInfo:
    def __init__(self, buff_state):
        self.skills = [BuffSkillInfo(s) for s in buff_state.get("buff_skills", [])]
        self.skill_ids = [skill.id for skill in self.skills]
        self.marks = [BuffMarkInfo(s) for s in buff_state.get("buff_marks", [])]
        self.marks_ids = [mark.id for mark in self.marks]
        self.marks_layers = [mark.layer for mark in self.marks]


class BuffSkillInfo:
    def __init__(self, buff_skill):
        self.id = _get(buff_skill, "configId", "config_id", default=0)
        self.start_time = _get(buff_skill, "startTime", default=0)
        self.times = _get(buff_skill, "times", default=0)


class BuffMarkInfo:
    def __init__(self, buff_mark):
        self.actor_id = _get(buff_mark, "origin_actorId", default=0)
        self.id = _get(buff_mark, "configId", "config_id", default=0)
        self.layer = _get(buff_mark, "layer", default=0)


class HitTargetInfo:
    def __init__(self, info):
        self.hit_target = _get(info, "hit_target", "hitTarget", default=0)
        self.skill_id = _get(info, "skill_id", "skillID", default=0)
        self.slot_type = _slot_type_to_name(_get(info, "slot_type", "slotType", default="SLOT_SKILL_VALID"))
