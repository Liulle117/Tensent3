#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Observation builder aligned with the "others" feature space.
"""

import math
import numpy as np

from agent_ppo.conf.conf import Args
from agent_ppo.feature.unpack_state_dict import Info, ActorInfo, HeroInfo, SlotInfo


def clip(value, minimum, maximum):
    return max(min(value, maximum), minimum)


def fix(value):
    return math.floor(value) if value > 0 else math.ceil(value)


class ObsBuilder:
    def __init__(self, logger=None):
        self.logger = logger
        self.reset()

    def reset(self):
        self.last_money = [None, None]
        self.next_cake_frame = [1778, 1778]

    def process_position(self, position):
        if position[0] == Info.UNSEEN_PADDING:
            return [0.0] * Args.DIM_DISTANCE

        unit_size = Args.RELATIVE_DISTANCE_UNIT_SIZE
        max_size = Args.RELATIVE_DISTANCE_MAX_SIZE
        max_idx = (max_size / unit_size + 1) / 2
        relative_pos = [
            int(clip(fix((position[index] - self.pos[index]) / unit_size), -max_idx, max_idx) + max_idx)
            for index in range(2)
        ]
        relative_distance = clip(math.dist(position, self.pos) / (max_size / 2), 0, 1)
        relative_dim = int(2 * max_idx + 1)
        x_relative = [0.0] * (relative_dim * 2 + 1)
        x_relative[relative_pos[0]] = 1.0
        x_relative[relative_pos[1] + relative_dim] = 1.0
        x_relative[-1] = relative_distance

        unit_size = Args.WHOLE_DISTANCE_UNIT_SIZE
        max_size = Args.WHOLE_DISTANCE_MAX_SIZE
        whole_dim = int(max_size / unit_size)
        whole_pos = [
            int(clip(math.floor((position[index] + max_size / 2) / unit_size), 0, whole_dim - 1))
            for index in range(2)
        ]
        whole_ratio = [
            clip((position[index] + max_size / 2) / unit_size - whole_pos[index], -1, 1) for index in range(2)
        ]
        x_whole = [0.0] * (whole_dim * 2 + 2)
        x_whole[whole_pos[0]] = 1.0
        x_whole[whole_pos[1] + whole_dim] = 1.0
        x_whole[-2] = whole_ratio[0]
        x_whole[-1] = whole_ratio[1]
        return x_relative + x_whole

    def process_unit(self, info: ActorInfo):
        x_pos = self.process_position(info.position)

        unit_size = Args.HP_UNIT_SIZE
        max_size = Args.HP_MAX_SIZE
        hp_dim = int(max_size / unit_size) + 2
        x_hp = [0.0] * (1 + hp_dim)
        x_hp[0] = info.hp / info.hp_max
        x_hp[1 + min(int(math.ceil(info.hp / unit_size)), hp_dim - 1)] = 1.0

        x_mark = [0.0] * Args.DIM_MARK
        feature_index = 0
        used_marks = 0
        for mark_id, max_layer in Args.MARK_ID_LAYERS.items():
            if mark_id in info.buff.marks_ids:
                idx = info.buff.marks_ids.index(mark_id)
                layer = max(min(info.buff.marks_layers[idx], max_layer), 0)
                x_mark[feature_index + layer] = 1.0
                used_marks += 1
            feature_index += max_layer + 1
        if used_marks < len(info.buff.marks_ids):
            x_mark[-1] = 1.0
        x_visible = [float(flag) for flag in info.camp_visible]
        return x_hp + x_mark + x_visible + x_pos

    def process_skill(self, info: SlotInfo):
        unit_size = Args.CD_UNIT_SIZE
        max_size = Args.CD_MAX_SIZE
        cd_dim = int(max_size / unit_size) + 2
        x_cd = [0.0] * (2 + cd_dim)
        x_cd[0] = info.cd / info.cd_max
        x_cd[1 + min(int(math.ceil(info.cd / unit_size)), cd_dim - 1)] = 1.0
        if not info.usable and info.level == 0:
            x_cd[-1] = 1.0
        return x_cd

    def process_money(self, money, is_enemy):
        index = int(is_enemy)
        delta = money - self.last_money[index]
        self.last_money[index] = money

        unit_size = Args.MONEY_UNIT_SIZE
        max_size = Args.MONEY_MAX_SIZE
        money_dim = int(max_size / unit_size) + 1
        x_money = [0.0] * (2 + money_dim)
        if 0 < delta < 20:
            x_money[-2] = 1.0
        else:
            x_money[max(min(int(math.floor(delta / unit_size)), money_dim - 1), 0)] = 1.0
        x_money[-1] = min(money / 10000, 1.0)
        return x_money

    def process_grass_region(self, position):
        centers = Args.GRASS_REGION_CENTERS
        region_count = len(centers)
        x_inside = [0.0] * region_count
        x_nearest = [0.0] * (region_count + 1)
        x_dist = [1.0]

        if position[0] == Info.UNSEEN_PADDING:
            x_nearest[-1] = 1.0
            return x_inside + x_nearest + x_dist

        distances = [math.dist(position, center) for center in centers]
        nearest_index = min(range(region_count), key=lambda idx: distances[idx])
        nearest_distance = distances[nearest_index]

        for idx, distance in enumerate(distances):
            if distance <= Args.GRASS_REGION_RADIUS:
                x_inside[idx] = 1.0

        if nearest_distance <= Args.GRASS_REGION_ATTACH_RADIUS:
            x_nearest[nearest_index] = 1.0
        else:
            x_nearest[-1] = 1.0

        x_dist[0] = clip(nearest_distance / Args.GRASS_REGION_ATTACH_RADIUS, 0.0, 1.0)
        return x_inside + x_nearest + x_dist

    def process_organ(self, hero: HeroInfo, enemy_sub_tower: ActorInfo):
        if enemy_sub_tower is None:
            return [0.0, 0.0]
        return [
            float(math.dist(hero.info.position, enemy_sub_tower.position) <= enemy_sub_tower.attack_range),
            float(hero.info.id == enemy_sub_tower.attack_target),
        ]

    def process_hero(self, hero: HeroInfo, is_enemy: bool, enemy_sub_tower: ActorInfo):
        x_unit = self.process_unit(hero.info)

        x_hero_id = [Args.HERO_CONFIG_ID.index(hero.info.config_id) if hero.info.config_id in Args.HERO_CONFIG_ID else -1]

        x_behave = [0.0] * (len(Args.HERO_BEHAVE) + 1)
        behave_index = -1
        if hero.info.behave in Args.HERO_BEHAVE:
            behave_index = Args.HERO_BEHAVE.index(hero.info.behave)
        x_behave[behave_index] = 1.0

        ep_dim = int(Args.EP_MAX_SIZE / Args.EP_UNIT_SIZE) + 1
        x_ep = [0.0] * (1 + ep_dim)
        x_ep[0] = hero.info.ep / hero.info.ep_max
        x_ep[1 + min(int(math.floor(hero.info.ep / Args.EP_UNIT_SIZE)), ep_dim - 1)] = 1.0

        skills = [hero.skill.first, hero.skill.second, hero.skill.thrid, hero.skill.flash, hero.skill.recover]
        x_skills = []
        for skill in skills:
            x_skills.extend(self.process_skill(skill))

        x_level = [0.0] * Args.LEVEL_MAX
        x_level[max(min(hero.level, Args.LEVEL_MAX), 1) - 1] = 1.0

        x_money = self.process_money(hero.money_total, is_enemy)
        x_grass = [float(hero.flag_in_grass)]
        x_grass_region = self.process_grass_region(hero.info.position)
        x_organ = self.process_organ(hero, enemy_sub_tower)

        x_buff = [0.0] * Args.DIM_BUFF
        for buff_id in hero.info.buff.skill_ids:
            if buff_id in Args.BUFFS:
                x_buff[Args.BUFFS.index(buff_id)] = 1.0
            else:
                x_buff[-1] = 1.0

        return (
            x_hero_id
            + x_behave
            + x_ep
            + x_skills
            + x_level
            + x_money
            + x_grass
            + x_grass_region
            + x_organ
            + x_buff
            + x_unit
        )

    def process_soldier(self, soldiers, opposed_sub_tower: ActorInfo):
        soldiers = sorted(soldiers, key=lambda soldier: math.dist(soldier.position, self.pos))[: Args.SOLDIER_MAX_NUM]
        x_soldiers = []
        masks = [0.0] * Args.SOLDIER_MAX_NUM
        soldier_prefix_dim = Args.DIM_SOLDIER - Args.DIM_UNIT

        for idx, soldier in enumerate(soldiers):
            x_soldier = [0.0] * soldier_prefix_dim
            behave_index = 2
            if soldier.behave in Args.SOLDIER_BEHAVE:
                behave_index = Args.SOLDIER_BEHAVE.index(soldier.behave)
            x_soldier[behave_index] = 1.0

            base_idx = len(Args.SOLDIER_BEHAVE) + 1
            for group_index, config_ids in enumerate(Args.SOLDIER_CONFIG_ID):
                if soldier.config_id in config_ids:
                    x_soldier[base_idx + group_index] = 1.0
            base_idx += len(Args.SOLDIER_CONFIG_ID)

            if opposed_sub_tower is not None:
                if math.dist(soldier.position, opposed_sub_tower.position) <= opposed_sub_tower.attack_range:
                    x_soldier[base_idx] = 1.0
                if soldier.id == opposed_sub_tower.attack_target:
                    x_soldier[base_idx + 1] = 1.0

            x_soldiers.extend(x_soldier + self.process_unit(soldier))
            masks[idx] = 1.0

        x_soldiers.extend([0.0] * (Args.DIM_SOLDIERS - len(x_soldiers)))
        return x_soldiers, masks

    def process_river_crab(self):
        x_behave = [0.0] * (len(Args.RIVER_CRAB_BEHAVE) + 1)
        mask = [0.0]
        crab = self.info.river_crab
        if crab is None:
            return [0.0] * Args.DIM_RIVER_CRAB, mask
        mask[0] = 1.0
        behave_index = -1
        if crab.behave in Args.RIVER_CRAB_BEHAVE:
            behave_index = Args.RIVER_CRAB_BEHAVE.index(crab.behave)
        x_behave[behave_index] = 1.0
        return x_behave + self.process_unit(crab), mask

    def process_sub_tower(self, sub_tower: ActorInfo, cake, is_enemy: bool):
        x_target = [0.0] * 5
        if sub_tower is None:
            return x_target + [0.0] * Args.DIM_UNIT

        if sub_tower.attack_target == 0:
            x_target[0] = 1.0
        else:
            target_type = self.info.id2type.get(sub_tower.attack_target)
            if target_type == "hero":
                x_target[1] = 1.0
            elif target_type == "soldier":
                x_target[2] = 1.0

        x_target[3] = float(cake is not None)
        enemy_index = int(is_enemy)
        if cake is not None:
            self.next_cake_frame[enemy_index] = self.n_frame + 76 * 30
            x_target[4] = 0.0
        else:
            x_target[4] = min((self.next_cake_frame[enemy_index] - self.n_frame) / (75 * 30), 1.0)
        return x_target + self.process_unit(sub_tower)

    def process_bullet(self, bullet):
        x_slot = [0.0] * (Args.DIM_BULLET - Args.DIM_DISTANCE)
        if bullet.slot_type in Args.BULLET_SLOT:
            x_slot[Args.BULLET_SLOT.index(bullet.slot_type)] = 1.0
        else:
            x_slot[-1] = 1.0
        return x_slot + self.process_position(bullet.position)

    def process_bullets(self):
        hero_bullets = sorted(self.info.bullets_enemy.hero, key=lambda bullet: math.dist(bullet.position, self.pos))
        hero_bullets = hero_bullets[: Args.BULLET_MAX_NUM - 1]
        x_bullets = []
        masks = [0.0] * Args.BULLET_MAX_NUM
        for idx, bullet in enumerate(hero_bullets):
            x_bullets.extend(self.process_bullet(bullet))
            masks[idx] = 1.0

        x_bullets.extend([0.0] * ((Args.BULLET_MAX_NUM - 1) * Args.DIM_BULLET - len(x_bullets)))
        organ_bullets = self.info.bullets_enemy.organ
        if len(organ_bullets) > 1:
            organ_bullets = sorted(organ_bullets, key=lambda bullet: math.dist(bullet.position, self.pos))
        if organ_bullets:
            x_bullets.extend(self.process_bullet(organ_bullets[0]))
            masks[-1] = 1.0
        x_bullets.extend([0.0] * (Args.DIM_BULLETS - len(x_bullets)))
        return x_bullets, masks

    def build_observation(self, info: Info, need_mask=False):
        self.info = info
        self.n_frame = info.n_frame
        self.pos = info.hero_our.info.position
        if self.last_money[0] is None:
            self.last_money = [info.hero_our.money_total, info.hero_enemy.money_total]

        x_hero_our = self.process_hero(info.hero_our, False, info.organ_enemy.sub_tower)
        x_hero_enemy = self.process_hero(info.hero_enemy, True, info.organ_our.sub_tower)

        x_soldier_our, mask_soldier_our = self.process_soldier(info.soldiers_our.merge, info.organ_enemy.sub_tower)
        x_soldier_enemy, mask_soldier_enemy = self.process_soldier(info.soldiers_enemy.merge, info.organ_our.sub_tower)
        mask_soldier = mask_soldier_our + mask_soldier_enemy

        x_river_crab, _ = self.process_river_crab()
        x_sub_tower_our = self.process_sub_tower(info.organ_our.sub_tower, info.cake_our, False)
        x_sub_tower_enemy = self.process_sub_tower(info.organ_enemy.sub_tower, info.cake_enemy, True)

        x_all_units = (
            x_hero_our
            + x_hero_enemy
            + x_soldier_our
            + x_soldier_enemy
            + x_river_crab
            + x_sub_tower_our
            + x_sub_tower_enemy
        )
        assert len(x_all_units) == Args.DIM_ALL_UNITS, f"{len(x_all_units)=}, {Args.DIM_ALL_UNITS=}"

        x_bullet, mask_bullet = self.process_bullets()
        observation = np.array(x_all_units + x_bullet, dtype=np.float32)
        if need_mask:
            return observation, (mask_soldier, mask_bullet)
        return observation
