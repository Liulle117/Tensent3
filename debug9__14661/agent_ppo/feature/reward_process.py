#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Reward shaping adapted from the reference PPO agent to the 2026 frame schema.
"""

import math

from agent_ppo.conf.conf import GameConfig

HERO_CONFIG_IDS = {112, 133}
ENHANCED_ATTACK_SKILL_IDS = {11200, 13300}
NORMAL_ATTACK_SLOT = "SLOT_SKILL_0"
SOLDIER_SUB_TYPES = {9, "ACTOR_SUB_SOLDIER"}
FOLLOW_WAVE_MIN_DISTANCE = 1800.0
FOLLOW_WAVE_MAX_DISTANCE = 6500.0
FOLLOW_WAVE_NEAR_DISTANCE = 1000.0
FOLLOW_WAVE_FAR_DISTANCE = 9000.0
OFF_LANE_DISTANCE = 12000.0
STUCK_MOVE_DISTANCE = 80.0
STUCK_LANE_DISTANCE = 8000.0
HOME_STRUCTURE_RADIUS = 6500.0
HOME_TOWER_BACK_PROJECTION = -0.08
HOME_CAMPING_MIN_HP_RATE = 0.5
WAVE_FRONT_PROJECTION_MARGIN = 0.02


def _sub_type_equals(value, numeric, text):
    return value == numeric or value == text


def _camp_index(camp):
    if isinstance(camp, str):
        if camp.startswith("PLAYERCAMP_") and camp[-1].isdigit():
            return int(camp[-1])
        return camp
    return camp


class RewardStruct:
    def __init__(self, m_weight=0.0):
        self.cur_frame_value = 0.0
        self.last_frame_value = 0.0
        self.value = 0.0
        self.weight = m_weight


def init_calc_frame_map():
    return {key: RewardStruct(weight) for key, weight in GameConfig.REWARD_WEIGHT_DICT.items()}


class GameRewardManager:
    def __init__(self, main_hero_runtime_id):
        self.main_hero_player_id = main_hero_runtime_id
        self.main_hero_camp = -1
        self.m_reward_value = {}
        self.m_cur_calc_frame_map = init_calc_frame_map()
        self.m_main_calc_frame_map = init_calc_frame_map()
        self.m_enemy_calc_frame_map = init_calc_frame_map()
        self.time_scale_arg = GameConfig.TIME_SCALE_ARG
        self.m_each_level_max_exp = {}
        self._last_soldier_positions = {}
        self._last_main_hero_position = None
        self._first_hero_hit_seen = False
        self._first_hit_reward_pending = 0.0
        self.init_max_exp_of_each_hero()

    def init_max_exp_of_each_hero(self):
        self.m_each_level_max_exp.clear()
        for level, exp in {
            1: 160,
            2: 298,
            3: 446,
            4: 524,
            5: 613,
            6: 713,
            7: 825,
            8: 950,
            9: 1088,
            10: 1240,
            11: 1406,
            12: 1585,
            13: 1778,
            14: 1984,
        }.items():
            self.m_each_level_max_exp[level] = exp

    def result(self, frame_data):
        self.frame_data_process(frame_data)
        self.get_reward(frame_data, self.m_reward_value)
        return self.m_reward_value

    def set_cur_calc_frame_vec(self, calc_frame_map, frame_data, camp):
        main_hero, enemy_hero = self._find_heroes(frame_data, camp)
        main_tower, enemy_tower = self._find_towers(frame_data, camp)
        main_spring, main_crystal = self._find_home_structures(frame_data, camp)
        if main_hero is None:
            return

        for reward_name, reward_struct in calc_frame_map.items():
            reward_struct.last_frame_value = reward_struct.cur_frame_value
            if reward_name == "money":
                reward_struct.cur_frame_value = self._hero_number(main_hero, "moneyCnt", "money", default=0)
            elif reward_name == "hp_point":
                max_hp = max(self._hero_number(main_hero, "max_hp", default=0), 1)
                hp = max(self._hero_number(main_hero, "hp", default=0), 0)
                reward_struct.cur_frame_value = math.sqrt(math.sqrt(hp / max_hp))
            elif reward_name == "ep_rate":
                max_ep = self._hero_number(main_hero, "max_ep", default=0)
                ep = self._hero_number(main_hero, "ep", default=0)
                reward_struct.cur_frame_value = 0 if max_ep <= 0 or self._hero_number(main_hero, "hp", default=0) <= 0 else ep / max_ep
            elif reward_name == "kill":
                reward_struct.cur_frame_value = self._hero_number(main_hero, "killCnt", "kill_count", "kill_num", default=0)
            elif reward_name == "death":
                reward_struct.cur_frame_value = self._hero_number(main_hero, "deadCnt", "death_count", "dead_num", default=0)
            elif reward_name == "tower_hp_point":
                reward_struct.cur_frame_value = 0.0 if main_tower is None else main_tower["hp"] / max(main_tower["max_hp"], 1)
            elif reward_name == "last_hit":
                reward_struct.cur_frame_value = self._calculate_last_hit(frame_data, main_hero, enemy_hero)
            elif reward_name == "exp":
                reward_struct.cur_frame_value = self.calculate_exp_sum(main_hero)
            elif reward_name == "forward":
                reward_struct.cur_frame_value = self.calculate_forward(frame_data, main_hero, main_tower, enemy_tower)
            elif reward_name == "lane_position":
                reward_struct.cur_frame_value = self.calculate_lane_position(main_hero, main_tower, enemy_tower)
            elif reward_name == "stuck_off_lane":
                reward_struct.cur_frame_value = self.calculate_stuck_off_lane(main_hero, main_tower, enemy_tower)
            elif reward_name == "home_camping":
                reward_struct.cur_frame_value = self.calculate_home_camping(
                    main_hero, main_tower, enemy_tower, main_spring, main_crystal
                )
            elif reward_name == "multi_source_damage":
                reward_struct.cur_frame_value = self._hero_number(
                    main_hero,
                    "totalBeHurtByHero",
                    "total_be_hurt_by_hero",
                    "be_hurt_hero_total",
                    default=0,
                )
            elif reward_name in {"poke_out_of_range", "enhanced_multi_hit", "enhanced_hit_hero"}:
                reward_struct.cur_frame_value = self.calculate_combat_event_value(reward_name, frame_data, main_hero)
            elif reward_name == "follow_moving_wave":
                reward_struct.cur_frame_value = self.calculate_follow_moving_wave(frame_data, main_hero)
            elif reward_name == "first_hit_hero":
                reward_struct.cur_frame_value = self._first_hit_reward_pending if camp == self.main_hero_camp else 0.0
            elif reward_name == "grass_ambush":
                reward_struct.cur_frame_value = self.calculate_grass_ambush(frame_data, main_hero, enemy_hero)
            elif reward_name == "river_crab_kill":
                reward_struct.cur_frame_value = self.calculate_river_crab_kill(frame_data, main_hero, enemy_hero)

    def _find_heroes(self, frame_data, camp):
        main_hero, enemy_hero = None, None
        for hero in frame_data.get("hero_states", []):
            if hero.get("camp") == camp:
                main_hero = hero
            else:
                enemy_hero = hero
        return main_hero, enemy_hero

    def _find_towers(self, frame_data, camp):
        main_tower, enemy_tower = None, None
        for organ in frame_data.get("npc_states", []):
            if not _sub_type_equals(organ.get("sub_type"), 21, "ACTOR_SUB_TOWER"):
                continue
            if organ.get("camp") == camp:
                main_tower = organ
            else:
                enemy_tower = organ
        return main_tower, enemy_tower

    def _find_home_structures(self, frame_data, camp):
        spring, crystal = None, None
        for organ in frame_data.get("npc_states", []):
            if organ.get("camp") != camp:
                continue
            sub_type = organ.get("sub_type")
            if _sub_type_equals(sub_type, 22, "ACTOR_SUB_TOWER_SPRING"):
                spring = organ
            elif _sub_type_equals(sub_type, 24, "ACTOR_SUB_CRYSTAL"):
                crystal = organ
        return spring, crystal

    def _hero_number(self, hero, *keys, default=0):
        values = hero.get("values", {})
        for key in keys:
            if key in hero:
                return hero[key]
            if key in values:
                return values[key]
        return default

    def _hero_id(self, hero):
        return hero.get("runtime_id", hero.get("player_id", 0))

    def _config_id(self, actor):
        return actor.get("config_id", actor.get("configId", 0))

    def _distance(self, actor_a, actor_b):
        loc_a = actor_a.get("location", {})
        loc_b = actor_b.get("location", {})
        return math.dist((loc_a.get("x", 0), loc_a.get("z", 0)), (loc_b.get("x", 0), loc_b.get("z", 0)))

    def _actor_type(self, frame_data, runtime_id):
        if runtime_id in (0, None):
            return "none"
        for hero in frame_data.get("hero_states", []):
            if self._hero_id(hero) == runtime_id:
                return "hero"
        for npc in frame_data.get("npc_states", []):
            if npc.get("runtime_id", npc.get("id")) == runtime_id:
                if npc.get("sub_type") in SOLDIER_SUB_TYPES:
                    return "soldier"
                if _sub_type_equals(npc.get("sub_type"), 21, "ACTOR_SUB_TOWER"):
                    return "organ"
                return "npc"
        return "unknown"

    def _find_actor(self, frame_data, runtime_id):
        for hero in frame_data.get("hero_states", []):
            if self._hero_id(hero) == runtime_id:
                return hero
        for npc in frame_data.get("npc_states", []):
            if npc.get("runtime_id", npc.get("id")) == runtime_id:
                return npc
        return None

    def _actor_key(self, actor):
        return actor.get("runtime_id", actor.get("id", actor.get("config_id", 0)))

    def _same_camp(self, actor_a, actor_b):
        return _camp_index(actor_a.get("camp")) == _camp_index(actor_b.get("camp"))

    def _is_alive(self, actor):
        return self._hero_number(actor, "hp", default=actor.get("hp", 0)) > 0

    def _camp_visible(self, actor):
        camp_visible = actor.get("camp_visible", [])
        return [bool(camp_visible[i]) if i < len(camp_visible) else False for i in range(2)]

    def _hidden_from_enemy(self, actor):
        camp = actor.get("camp")
        if camp not in (1, 2):
            return False
        visible = self._camp_visible(actor)
        enemy_index = 1 if camp == 1 else 0
        return not visible[enemy_index]

    def _is_enhanced_attack_hit(self, hit_info):
        skill_id = hit_info.get("skill_id", hit_info.get("skillID", 0))
        slot_type = hit_info.get("slot_type", hit_info.get("slotType", ""))
        return skill_id in ENHANCED_ATTACK_SKILL_IDS or (
            slot_type == NORMAL_ATTACK_SLOT and skill_id in ENHANCED_ATTACK_SKILL_IDS
        )

    def _hit_target_infos(self, hero):
        direct_infos = hero.get("hit_target_info", [])
        if direct_infos:
            return direct_infos
        hit_infos = []
        skill_state = hero.get("skill_state", {})
        for slot_state in skill_state.get("slot_states", []):
            hit_target = slot_state.get("hit_target", slot_state.get("hitTarget", 0))
            if hit_target:
                hit_infos.append(
                    {
                        "hit_target": hit_target,
                        "skill_id": slot_state.get("skill_id", slot_state.get("skillID", 0)),
                        "slot_type": slot_state.get("slot_type", slot_state.get("slotType", "")),
                    }
                )
        return hit_infos

    def _is_targeting(self, actor, target_id):
        attack_target = actor.get("attack_target", actor.get("attackTarget", 0))
        if attack_target == target_id:
            return True
        skill_state = actor.get("skill_state", {})
        for slot_state in skill_state.get("slot_states", []):
            if slot_state.get("hit_target", slot_state.get("hitTarget", 0)) == target_id:
                return True
        return False

    def _is_soldier_moving(self, soldier):
        behav_mode = soldier.get("behav_mode", soldier.get("behavMode", ""))
        if behav_mode in {"Attack_Path", "Move", "Direction_Move", "State_Move"}:
            return True
        speed = soldier.get("speed", soldier.get("move_speed", soldier.get("moveSpeed", 0)))
        if isinstance(speed, (int, float)) and abs(speed) > 1e-5:
            return True
        key = self._actor_key(soldier)
        loc = soldier.get("location", {})
        cur_pos = (loc.get("x", 0), loc.get("z", 0))
        last_pos = self._last_soldier_positions.get(key)
        return last_pos is not None and math.dist(cur_pos, last_pos) > 1.0

    def _enemy_soldier_is_hitting(self, frame_data, main_hero):
        main_id = self._hero_id(main_hero)
        for npc in frame_data.get("npc_states", []):
            if npc.get("camp") == main_hero.get("camp"):
                continue
            if npc.get("sub_type") not in SOLDIER_SUB_TYPES:
                continue
            if self._is_targeting(npc, main_id):
                return True
        return False

    def calculate_combat_event_value(self, reward_name, frame_data, main_hero):
        if self._config_id(main_hero) not in HERO_CONFIG_IDS:
            return 0.0

        enemy_hits = self._enemy_enhanced_hits(frame_data, main_hero)
        if not enemy_hits:
            return 0.0

        if reward_name == "enhanced_multi_hit":
            return max(len({target_id for target_id, _, _ in enemy_hits}) - 1, 0)
        if reward_name == "enhanced_hit_hero":
            return float(len({target_id for target_id, target_type, _ in enemy_hits if target_type == "hero"}))
        if reward_name == "poke_out_of_range":
            attack_range = self._hero_number(main_hero, "attack_range", "attackRange", default=0)
            if attack_range <= 0:
                return 0.0
            poke_count = 0
            for _, target_type, target in enemy_hits:
                if target_type != "hero":
                    continue
                if self._distance(main_hero, target) > attack_range:
                    poke_count += 1
            return float(poke_count)
        return 0.0

    def _enemy_enhanced_hits(self, frame_data, main_hero):
        hits = []
        for hit in self._hit_target_infos(main_hero):
            if not self._is_enhanced_attack_hit(hit):
                continue
            target_id = hit.get("hit_target", hit.get("hitTarget", 0))
            if not target_id:
                continue
            target = self._find_actor(frame_data, target_id)
            if target is None or self._same_camp(main_hero, target):
                continue
            target_type = self._actor_type(frame_data, target_id)
            if target_type in {"unknown", "none"}:
                continue
            hits.append((target_id, target_type, target))
        return hits

    def calculate_follow_moving_wave(self, frame_data, main_hero):
        if not self._is_alive(main_hero):
            return 0.0
        loc = main_hero.get("location", {})
        hero_pos = (loc.get("x", 0), loc.get("z", 0))
        if self._last_main_hero_position is not None and math.dist(hero_pos, self._last_main_hero_position) <= 1.0:
            return 0.0

        moving_soldiers = [
            npc
            for npc in frame_data.get("npc_states", [])
            if npc.get("camp") == main_hero.get("camp")
            and npc.get("sub_type") in SOLDIER_SUB_TYPES
            and self._is_alive(npc)
            and self._is_soldier_moving(npc)
        ]
        if not moving_soldiers:
            return 0.0

        nearest_dist = min(self._distance(main_hero, soldier) for soldier in moving_soldiers)
        if FOLLOW_WAVE_MIN_DISTANCE <= nearest_dist <= FOLLOW_WAVE_MAX_DISTANCE:
            return 1.0
        if FOLLOW_WAVE_NEAR_DISTANCE <= nearest_dist < FOLLOW_WAVE_MIN_DISTANCE:
            return (nearest_dist - FOLLOW_WAVE_NEAR_DISTANCE) / (
                FOLLOW_WAVE_MIN_DISTANCE - FOLLOW_WAVE_NEAR_DISTANCE
            )
        if FOLLOW_WAVE_MAX_DISTANCE < nearest_dist <= FOLLOW_WAVE_FAR_DISTANCE:
            return (FOLLOW_WAVE_FAR_DISTANCE - nearest_dist) / (
                FOLLOW_WAVE_FAR_DISTANCE - FOLLOW_WAVE_MAX_DISTANCE
            )
        return 0.0

    def calculate_grass_ambush(self, frame_data, main_hero, enemy_hero):
        value = 0.0
        if main_hero is not None and self._hidden_from_enemy(main_hero) and self._hero_hits_enemy_hero(frame_data, main_hero):
            value += 1.0
        if enemy_hero is not None and self._hidden_from_enemy(enemy_hero) and self._hero_hits_enemy_hero(frame_data, enemy_hero):
            value -= 1.0
        return value

    def calculate_river_crab_kill(self, frame_data, main_hero, enemy_hero):
        value = 0.0
        main_id = self._hero_id(main_hero) if main_hero is not None else None
        enemy_id = self._hero_id(enemy_hero) if enemy_hero is not None else None
        for dead_action in frame_data.get("frame_action", {}).get("dead_action", []):
            death_info = dead_action.get("death", {})
            if self._config_id(death_info) != 6827:
                continue
            killer_id = dead_action.get("killer", {}).get("runtime_id")
            if killer_id == main_id:
                value += 1.0
            elif killer_id == enemy_id:
                value -= 1.0
        return value

    def _calculate_last_hit(self, frame_data, main_hero, enemy_hero):
        value = 0.0
        main_id = main_hero.get("runtime_id")
        enemy_id = enemy_hero.get("runtime_id") if enemy_hero else None
        for dead_action in frame_data.get("frame_action", {}).get("dead_action", []):
            killer_id = dead_action.get("killer", {}).get("runtime_id")
            death_info = dead_action.get("death", {})
            sub_type = death_info.get("sub_type")
            is_soldier = sub_type in (9, "ACTOR_SUB_SOLDIER")
            if not is_soldier:
                continue
            if killer_id == main_id:
                value += 1.0
            elif enemy_id is not None and killer_id == enemy_id:
                value -= 1.0
        return value

    def calculate_exp_sum(self, hero):
        level = int(self._hero_number(hero, "level", default=1))
        exp_sum = 0.0
        for i in range(1, min(level, 15)):
            exp_sum += self.m_each_level_max_exp.get(i, 0)
        exp_sum += self._hero_number(hero, "exp", default=0)
        return exp_sum

    def calculate_forward(self, frame_data, main_hero, main_tower, enemy_tower):
        if main_tower is None or enemy_tower is None:
            return 0.0
        hero_projection = self._lane_projection(main_hero, main_tower, enemy_tower)
        wave_front_projection = self._own_soldier_front_projection(frame_data, main_hero, main_tower, enemy_tower)
        if (
            hero_projection is not None
            and wave_front_projection is not None
            and hero_projection > wave_front_projection + WAVE_FRONT_PROJECTION_MARGIN
        ):
            return 0.0

        main_tower_pos = (main_tower["location"]["x"], main_tower["location"]["z"])
        enemy_tower_pos = (enemy_tower["location"]["x"], enemy_tower["location"]["z"])
        hero_pos = (main_hero["location"]["x"], main_hero["location"]["z"])
        dist_hero2emy = math.dist(hero_pos, enemy_tower_pos)
        dist_main2emy = max(math.dist(main_tower_pos, enemy_tower_pos), 1.0)
        hp_rate = self._hero_number(main_hero, "hp", default=0) / max(self._hero_number(main_hero, "max_hp", default=1), 1)
        if hp_rate > 0.99 and dist_hero2emy > dist_main2emy:
            return (dist_main2emy - dist_hero2emy) / dist_main2emy
        return 0.0

    def _own_soldier_front_projection(self, frame_data, main_hero, main_tower, enemy_tower):
        projections = []
        for npc in frame_data.get("npc_states", []):
            if npc.get("camp") != main_hero.get("camp"):
                continue
            if npc.get("sub_type") not in SOLDIER_SUB_TYPES:
                continue
            if not self._is_alive(npc):
                continue
            projection = self._lane_projection(npc, main_tower, enemy_tower)
            if projection is not None:
                projections.append(projection)
        if not projections:
            return None
        return max(projections)

    def calculate_lane_position(self, main_hero, main_tower, enemy_tower):
        lane_distance = self._distance_to_lane(main_hero, main_tower, enemy_tower)
        if lane_distance is None:
            return 0.0
        return -min(lane_distance / OFF_LANE_DISTANCE, 1.5)

    def calculate_stuck_off_lane(self, main_hero, main_tower, enemy_tower):
        if self._last_main_hero_position is None or not self._is_alive(main_hero):
            return 0.0

        loc = main_hero.get("location", {})
        hero_pos = (loc.get("x", 0), loc.get("z", 0))
        moved_distance = math.dist(hero_pos, self._last_main_hero_position)
        if moved_distance > STUCK_MOVE_DISTANCE:
            return 0.0

        lane_distance = self._distance_to_lane(main_hero, main_tower, enemy_tower)
        if lane_distance is None or lane_distance < STUCK_LANE_DISTANCE:
            return 0.0
        return 1.0

    def calculate_home_camping(self, main_hero, main_tower, enemy_tower, main_spring, main_crystal):
        if not self._is_alive(main_hero):
            return 0.0
        hp_rate = self._hero_number(main_hero, "hp", default=0) / max(
            self._hero_number(main_hero, "max_hp", default=1), 1
        )
        if hp_rate < HOME_CAMPING_MIN_HP_RATE:
            return 0.0

        for home_structure in (main_spring, main_crystal):
            if home_structure is not None and self._distance(main_hero, home_structure) <= HOME_STRUCTURE_RADIUS:
                return 1.0

        projection = self._lane_projection(main_hero, main_tower, enemy_tower)
        if projection is not None and projection < HOME_TOWER_BACK_PROJECTION:
            return min(abs(projection) / abs(HOME_TOWER_BACK_PROJECTION), 3.0)
        return 0.0

    def _distance_to_lane(self, main_hero, main_tower, enemy_tower):
        lane_info = self._lane_geometry(main_hero, main_tower, enemy_tower)
        if lane_info is None:
            return None
        hero_pos, lane_start, lane_x, lane_z, lane_len_sq = lane_info
        rel_x = hero_pos[0] - lane_start[0]
        rel_z = hero_pos[1] - lane_start[1]
        projection = max(0.0, min(1.0, (rel_x * lane_x + rel_z * lane_z) / lane_len_sq))
        closest = (lane_start[0] + projection * lane_x, lane_start[1] + projection * lane_z)
        return math.dist(hero_pos, closest)

    def _lane_projection(self, main_hero, main_tower, enemy_tower):
        lane_info = self._lane_geometry(main_hero, main_tower, enemy_tower)
        if lane_info is None:
            return None
        hero_pos, lane_start, lane_x, lane_z, lane_len_sq = lane_info
        rel_x = hero_pos[0] - lane_start[0]
        rel_z = hero_pos[1] - lane_start[1]
        return (rel_x * lane_x + rel_z * lane_z) / lane_len_sq

    def _lane_geometry(self, main_hero, main_tower, enemy_tower):
        if main_tower is None or enemy_tower is None:
            return None
        hero_loc = main_hero.get("location", {})
        main_loc = main_tower.get("location", {})
        enemy_loc = enemy_tower.get("location", {})
        hero_pos = (hero_loc.get("x", 0.0), hero_loc.get("z", 0.0))
        lane_start = (main_loc.get("x", 0.0), main_loc.get("z", 0.0))
        lane_end = (enemy_loc.get("x", 0.0), enemy_loc.get("z", 0.0))
        lane_x = lane_end[0] - lane_start[0]
        lane_z = lane_end[1] - lane_start[1]
        lane_len_sq = lane_x * lane_x + lane_z * lane_z
        if lane_len_sq <= 1.0:
            return None
        return hero_pos, lane_start, lane_x, lane_z, lane_len_sq

    def frame_data_process(self, frame_data):
        main_camp, enemy_camp = -1, -1
        for hero in frame_data.get("hero_states", []):
            if hero.get("runtime_id") == self.main_hero_player_id or hero.get("player_id") == self.main_hero_player_id:
                main_camp = hero.get("camp")
                self.main_hero_camp = main_camp
            else:
                enemy_camp = hero.get("camp")
        self._update_first_hit_reward(frame_data, main_camp, enemy_camp)
        self.set_cur_calc_frame_vec(self.m_main_calc_frame_map, frame_data, main_camp)
        self.set_cur_calc_frame_vec(self.m_enemy_calc_frame_map, frame_data, enemy_camp)
        self._update_main_hero_position(frame_data)
        self._update_soldier_positions(frame_data)

    def get_reward(self, frame_data, reward_dict):
        reward_dict.clear()
        frame_no = frame_data.get("frame_no", frame_data.get("frameNo", 0))
        reward_sum = 0.0

        for reward_name, reward_struct in self.m_cur_calc_frame_map.items():
            if reward_name == "hp_point":
                main_last = self.m_main_calc_frame_map[reward_name].last_frame_value
                enemy_last = self.m_enemy_calc_frame_map[reward_name].last_frame_value
                main_cur = self.m_main_calc_frame_map[reward_name].cur_frame_value
                enemy_cur = self.m_enemy_calc_frame_map[reward_name].cur_frame_value
                if main_last == 0.0 and enemy_last == 0.0:
                    reward_struct.value = 0.0
                else:
                    reward_struct.value = (main_cur - enemy_cur) - (main_last - enemy_last)
            elif reward_name == "ep_rate":
                reward_struct.value = (
                    self.m_main_calc_frame_map[reward_name].cur_frame_value
                    - self.m_main_calc_frame_map[reward_name].last_frame_value
                    if self.m_main_calc_frame_map[reward_name].last_frame_value > 0
                    else 0.0
                )
            elif reward_name == "exp":
                main_hero = next(
                    (
                        hero
                        for hero in frame_data.get("hero_states", [])
                        if hero.get("runtime_id") == self.main_hero_player_id or hero.get("player_id") == self.main_hero_player_id
                    ),
                    None,
                )
                if main_hero and self._hero_number(main_hero, "level", default=1) >= 15:
                    reward_struct.value = 0.0
                else:
                    reward_struct.value = self._zero_sum_delta(reward_name)
            elif reward_name == "forward":
                reward_struct.value = self.m_main_calc_frame_map[reward_name].cur_frame_value
                if GameConfig.REMOVE_FORWARD_AFTER is not None and frame_no > GameConfig.REMOVE_FORWARD_AFTER:
                    reward_struct.value = 0.0
            elif reward_name in {"lane_position", "stuck_off_lane", "home_camping"}:
                reward_struct.value = self.m_main_calc_frame_map[reward_name].cur_frame_value
            elif reward_name == "last_hit":
                reward_struct.value = self.m_main_calc_frame_map[reward_name].cur_frame_value
            elif reward_name == "multi_source_damage":
                main_hero = self._main_hero(frame_data)
                hero_hurt_delta = self._zero_sum_delta_from_map(self.m_main_calc_frame_map, reward_name)
                reward_struct.value = (
                    1.0
                    if main_hero is not None
                    and hero_hurt_delta > 0
                    and self._enemy_soldier_is_hitting(frame_data, main_hero)
                    else 0.0
                )
            elif reward_name in {
                "poke_out_of_range",
                "enhanced_multi_hit",
                "enhanced_hit_hero",
                "follow_moving_wave",
                "first_hit_hero",
                "grass_ambush",
                "river_crab_kill",
            }:
                reward_struct.value = self.m_main_calc_frame_map[reward_name].cur_frame_value
            else:
                reward_struct.value = self._zero_sum_delta(reward_name)

            time_scale = 1.0
            if self.time_scale_arg > 0 and reward_name not in GameConfig.REWARD_WITHOUT_TIME_SCALE:
                time_scale = math.pow(0.6, frame_no / self.time_scale_arg)

            reward_dict[f"{reward_name}_origin"] = reward_struct.value
            reward_dict[f"{reward_name}_weight"] = reward_struct.value * reward_struct.weight * time_scale
            reward_sum += reward_dict[f"{reward_name}_weight"]

        reward_dict["reward_sum"] = reward_sum

    def _zero_sum_delta(self, reward_name):
        cur = (
            self.m_main_calc_frame_map[reward_name].cur_frame_value
            - self.m_enemy_calc_frame_map[reward_name].cur_frame_value
        )
        last = (
            self.m_main_calc_frame_map[reward_name].last_frame_value
            - self.m_enemy_calc_frame_map[reward_name].last_frame_value
        )
        return cur - last

    def _zero_sum_delta_from_map(self, calc_frame_map, reward_name):
        return calc_frame_map[reward_name].cur_frame_value - calc_frame_map[reward_name].last_frame_value

    def _main_hero(self, frame_data):
        return next(
            (
                hero
                for hero in frame_data.get("hero_states", [])
                if hero.get("runtime_id") == self.main_hero_player_id or hero.get("player_id") == self.main_hero_player_id
            ),
            None,
        )

    def _hero_hits_enemy_hero(self, frame_data, hero):
        if hero is None:
            return False
        for hit in self._hit_target_infos(hero):
            target_id = hit.get("hit_target", hit.get("hitTarget", 0))
            target = self._find_actor(frame_data, target_id)
            if target is not None and not self._same_camp(hero, target) and self._actor_type(frame_data, target_id) == "hero":
                return True
        return False

    def _update_first_hit_reward(self, frame_data, main_camp, enemy_camp):
        self._first_hit_reward_pending = 0.0
        if self._first_hero_hit_seen:
            return

        main_hero, _ = self._find_heroes(frame_data, main_camp)
        enemy_hero, _ = self._find_heroes(frame_data, enemy_camp)
        main_hits = self._hero_hits_enemy_hero(frame_data, main_hero)
        enemy_hits = self._hero_hits_enemy_hero(frame_data, enemy_hero)
        if main_hits or enemy_hits:
            self._first_hit_reward_pending = 1.0 if main_hits and not enemy_hits else 0.0
            self._first_hero_hit_seen = True

    def _update_soldier_positions(self, frame_data):
        positions = {}
        for npc in frame_data.get("npc_states", []):
            if npc.get("sub_type") not in SOLDIER_SUB_TYPES:
                continue
            loc = npc.get("location", {})
            positions[self._actor_key(npc)] = (loc.get("x", 0), loc.get("z", 0))
        self._last_soldier_positions = positions

    def _update_main_hero_position(self, frame_data):
        main_hero = self._main_hero(frame_data)
        if main_hero is None:
            return
        loc = main_hero.get("location", {})
        self._last_main_hero_position = (loc.get("x", 0), loc.get("z", 0))
