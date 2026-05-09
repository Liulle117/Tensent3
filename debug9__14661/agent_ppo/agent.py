#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import os
import random
from agent_ppo.model.model import Model
from agent_ppo.feature.definition import *
import numpy as np
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.conf.conf import Config
from agent_ppo.feature.reward_process import GameRewardManager
from torch.optim.lr_scheduler import LambdaLR
from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.feature.feature_process import FeatureProcess


# Available summoner skills / 可选召唤师技能
SUMMONER_SKILL_MAP = {
    80102: "治疗",
    80109: "疾跑",
    80104: "惩击",
    80108: "终结",
    80110: "狂暴",
    80105: "干扰",
    80103: "晕眩",
    80107: "净化",
    80121: "弱化",
    80115: "闪现",
}
SUMMONER_SKILL_IDS = list(SUMMONER_SKILL_MAP.keys())
DEFAULT_SUMMONER_SKILL_ID = 80110

MOVE_BUTTON = 2
NORMAL_ATTACK_BUTTON = 3
SKILL_BUTTONS = (4, 5, 6)
TARGET_NONE = 0
TARGET_ENEMY_HERO = 1
TARGET_ENEMY_SOLDIER_START = 3
TARGET_ENEMY_SOLDIER_END = 6

# The frame protocol exposes normal attack range, but not a stable per-skill
# cast range. Keep these conservative to stop blind/long-distance skill casts.
DEFAULT_SKILL_RANGE_SCALE = {
    NORMAL_ATTACK_BUTTON: 1.0,
    4: 1.25,
    5: 1.15,
    6: 1.6,
}
HERO_SKILL_RANGE = {
    112: {4: 8500, 5: 14000, 6: 11000},
    133: {4: 7000, 5: 5500, 6: 9500},
}


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        self.cur_model_name = ""
        self.device = device
        # Create Model and convert the model to achannel-last memory format to achieve better performance.
        # 创建模型, 将模型转换为通道后内存格式，以获得更好的性能。
        self.model = Model().to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)

        # config info
        # 配置信息
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE

        # env info
        # 环境信息
        self.hero_camp = 0
        self.player_id = 0
        self.env_id = None

        # learning info
        # 学习信息
        self.train_step = 0
        self.lr = Config.INIT_LEARNING_RATE_START
        parameters = self.model.parameters()
        self.optimizer = torch.optim.Adam(params=parameters, lr=self.lr, betas=(0.9, 0.999), eps=1e-8)
        self.parameters = [p for param_group in self.optimizer.param_groups for p in param_group["params"]]
        self.target_lr = Config.TARGET_LR
        self.target_step = Config.TARGET_STEP
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self.lr_lambda)

        # tools
        # 工具
        self.reward_manager = None
        self.logger = logger
        self.monitor = monitor
        self._protocol_logged = False

        self.algorithm = Algorithm(self.model, self.optimizer, self.scheduler, self.device, self.logger, self.monitor)

        super().__init__(agent_type, device, logger, monitor)

    def lr_lambda(self, step):
        # Define learning rate decay function
        # 定义学习率衰减函数
        if step > self.target_step:
            return self.target_lr / self.lr
        else:
            return 1.0 - ((1.0 - self.target_lr / self.lr) * step / self.target_step)

    def init_config(self, config_data):
        # Select summoner skill for each hero based on hero lineup of both camps
        # 根据双方阵营英雄阵容，为己方每个英雄选择召唤师技能
        my_heroes = config_data.get("my_heroes", [])
        select_skills = {}
        for hero_id in my_heroes:
            skill_id = DEFAULT_SUMMONER_SKILL_ID
            select_skills[hero_id] = skill_id
        return select_skills

    def reset(self, observation):
        # Reset function, called at the beginning of each episode
        # 重置函数，每局开始时调用
        self.hero_camp = observation["camp"]
        self.player_id = observation["player_id"]
        self.lstm_hidden = np.zeros([self.lstm_unit_size])
        self.lstm_cell = np.zeros([self.lstm_unit_size])
        self.reward_manager = GameRewardManager(self.player_id)
        self.feature_processes = FeatureProcess(self.hero_camp)
        self.obs_data = None
        self.act_data = None
        self._log_observation_protocol_once(observation)

    def _log_observation_protocol_once(self, observation):
        if self._protocol_logged:
            return
        try:
            frame = observation.get("frame_state", {})
            if not frame.get("hero_states"):
                return
            self._protocol_logged = True
            heroes = [
                {
                    "runtime_id": hero.get("runtime_id"),
                    "player_id": hero.get("player_id"),
                    "config_id": hero.get("config_id"),
                    "camp": hero.get("camp"),
                    "location": hero.get("location"),
                }
                for hero in frame.get("hero_states", [])
            ]
            towers = [
                {
                    "runtime_id": npc.get("runtime_id"),
                    "config_id": npc.get("config_id"),
                    "camp": npc.get("camp"),
                    "sub_type": npc.get("sub_type"),
                    "location": npc.get("location"),
                }
                for npc in frame.get("npc_states", [])
                if npc.get("sub_type") in (21, "ACTOR_SUB_TOWER")
            ]
            message = (
                "observation protocol "
                f"keys={list(observation.keys())}, "
                f"player_id={observation.get('player_id')}, "
                f"player_camp={observation.get('player_camp')}, "
                f"camp={observation.get('camp')}, "
                f"heroes={heroes}, "
                f"towers={towers}"
            )
            if self.logger is not None:
                self.logger.info(message)
            else:
                print(message)
        except Exception as exc:
            if self.logger is not None:
                self.logger.warning(f"failed to log observation protocol: {exc}")

    @staticmethod
    def _has_valid_frame(observation):
        frame = observation.get("frame_state", {}) if isinstance(observation, dict) else {}
        return bool(frame.get("hero_states") and frame.get("npc_states") and observation.get("legal_action"))

    def _model_inference(self, list_obs_data):
        # Using the network for inference
        # 使用网络进行推理
        feature = [obs_data.feature for obs_data in list_obs_data]
        legal_action = [obs_data.legal_action for obs_data in list_obs_data]
        lstm_cell = [obs_data.lstm_cell for obs_data in list_obs_data]
        lstm_hidden = [obs_data.lstm_hidden for obs_data in list_obs_data]

        input_list = [np.array(feature), np.array(lstm_cell), np.array(lstm_hidden)]
        torch_inputs = [torch.from_numpy(nparr).to(torch.float32).to(self.device) for nparr in input_list]
        for i, data in enumerate(torch_inputs):
            data = data.reshape(-1)
            torch_inputs[i] = data.float()

        feature, lstm_cell, lstm_hidden = torch_inputs
        feature_vec = feature.reshape(-1, self.seri_vec_split_shape[0][0])
        lstm_hidden_state = lstm_hidden.reshape(-1, self.lstm_unit_size)
        lstm_cell_state = lstm_cell.reshape(-1, self.lstm_unit_size)

        format_inputs = [feature_vec, lstm_hidden_state, lstm_cell_state]

        self.model.set_eval_mode()
        with torch.no_grad():
            output_list = self.model(format_inputs, inference=True)

        np_output = []
        for output in output_list:
            np_output.append(output.detach().cpu().numpy())

        logits, value_output, _lstm_cell, _lstm_hidden = np_output[:4]
        value = value_output

        _lstm_cell = _lstm_cell.squeeze(axis=0)
        _lstm_hidden = _lstm_hidden.squeeze(axis=0)

        list_act_data = list()
        for i in range(len(legal_action)):
            prob, d_prob, action, d_action = self._sample_masked_action(logits[i], legal_action[i])
            list_act_data.append(
                ActData(
                    action=action,
                    d_action=d_action,
                    prob=prob,
                    d_prob=d_prob,
                    value=value[i],
                    value_head=value_output[i],
                    lstm_cell=_lstm_cell[i],
                    lstm_hidden=_lstm_hidden[i],
                )
            )
        return list_act_data

    def predict(self, observation):
        # Prediction function, usually called during training
        # Returns a random sampling action
        # 预测函数，通常在训练时调用，返回随机采样动作
        if not self._has_valid_frame(observation):
            return list(NONE_ACTION)
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        self.update_status(obs_data, act_data)
        action = self.action_process(observation, act_data, True)
        return action

    def exploit(self, observation):
        # Exploitation function, usually called during evaluation
        # Returns the action with the highest probability
        # 利用函数，在评估时调用，返回最大概率动作
        if not self._has_valid_frame(observation):
            return list(NONE_ACTION)
        obs_data = self.observation_process(observation)
        act_data = self._model_inference([obs_data])[0]
        self.update_status(obs_data, act_data)
        d_action = self.action_process(observation, act_data, False)
        return d_action

    def observation_process(self, observation):
        feature = self.feature_processes.process_feature(observation)
        feature_dim = len(feature)
        expected_dim = self.seri_vec_split_shape[0][0]
        if feature_dim != expected_dim:
            raise ValueError(
                f"feature dimension mismatch: got {feature_dim}, expected {expected_dim}. "
                "Please sync agent_ppo/feature/feature_process/__init__.py, "
                "agent_ppo/feature/obs_builder.py, and agent_ppo/feature/unpack_state_dict.py."
            )
        feature_vec, legal_action = (
            feature,
            observation["legal_action"],
        )
        return ObsData(
            feature=feature_vec, legal_action=legal_action, lstm_cell=self.lstm_cell, lstm_hidden=self.lstm_hidden
        )

    def action_process(self, observation, act_data, is_stochastic):
        if is_stochastic:
            # Use stochastic sampling action
            # 采用随机采样动作 action
            action = self._normalize_action(act_data.action)
        else:
            # Use the action with the highest probability
            # 采用最大概率动作 d_action
            action = self._normalize_action(act_data.d_action)
        return self._apply_action_prior(observation, action)

    @staticmethod
    def _normalize_action(action):
        if action is None:
            return list(NONE_ACTION)
        if hasattr(action, "tolist"):
            action = action.tolist()
        if isinstance(action, tuple):
            action = list(action)
        if isinstance(action, list) and len(action) == 1:
            first = action[0]
            if first is None:
                return list(NONE_ACTION)
            if hasattr(first, "tolist"):
                first = first.tolist()
            if isinstance(first, tuple):
                first = list(first)
            if isinstance(first, list):
                action = first
        if not isinstance(action, list) or len(action) != 6:
            return list(NONE_ACTION)
        try:
            return [int(value) for value in action]
        except (TypeError, ValueError):
            return list(NONE_ACTION)

    @staticmethod
    def _get(mapping, *keys, default=None):
        for key in keys:
            if isinstance(mapping, dict) and key in mapping:
                return mapping[key]
        return default

    @staticmethod
    def _camp_to_index(camp):
        if isinstance(camp, str):
            if camp == "PLAYERCAMP_MID":
                return -1
            if camp.startswith("PLAYERCAMP_") and camp[-1].isdigit():
                return int(camp[-1]) - 1
            return -1
        if isinstance(camp, int):
            if camp in (1, 2):
                return camp - 1
            if camp in (0, 1):
                return camp
        return -1

    @staticmethod
    def _position(actor):
        location = actor.get("location", {}) if isinstance(actor, dict) else {}
        return np.array(
            [
                float(location.get("x", 100000)),
                float(location.get("z", 100000)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _is_visible(actor):
        pos = Agent._position(actor)
        return bool(np.all(np.abs(pos) < 99999))

    @staticmethod
    def _is_soldier(npc):
        sub_type = npc.get("sub_type")
        return sub_type == 9 or sub_type == "ACTOR_SUB_SOLDIER"

    @staticmethod
    def _is_tower(npc):
        sub_type = npc.get("sub_type")
        return sub_type == 21 or sub_type == "ACTOR_SUB_TOWER"

    @staticmethod
    def _distance(actor_a, actor_b):
        return float(np.linalg.norm(Agent._position(actor_a) - Agent._position(actor_b)))

    def _split_prior_units(self, observation):
        frame = observation.get("frame_state", {})
        hero_states = frame.get("hero_states", [])
        npc_states = frame.get("npc_states", [])
        player_id = observation.get("player_id", self.player_id)

        my_hero = None
        for hero in hero_states:
            if hero.get("player_id") == player_id or hero.get("runtime_id") == player_id:
                my_hero = hero
                break
        if my_hero is None and hero_states:
            my_hero = hero_states[0]

        my_camp = self._camp_to_index(self._get(my_hero, "camp", default=observation.get("camp", 0)))
        enemy_camp = 1 - my_camp if my_camp in (0, 1) else -1

        enemy_heroes = [
            hero
            for hero in hero_states
            if self._camp_to_index(hero.get("camp")) == enemy_camp
            and self._get(hero, "hp", default=1) > 0
            and self._is_visible(hero)
        ]
        enemy_soldiers = [
            npc
            for npc in npc_states
            if self._camp_to_index(npc.get("camp")) == enemy_camp
            and self._is_soldier(npc)
            and self._get(npc, "hp", default=1) > 0
            and self._is_visible(npc)
        ]
        ally_soldiers = [
            npc
            for npc in npc_states
            if self._camp_to_index(npc.get("camp")) == my_camp
            and self._is_soldier(npc)
            and self._get(npc, "hp", default=1) > 0
            and self._is_visible(npc)
        ]
        enemy_towers = [
            npc
            for npc in npc_states
            if self._camp_to_index(npc.get("camp")) == enemy_camp
            and self._is_tower(npc)
            and self._get(npc, "hp", default=1) > 0
            and self._is_visible(npc)
        ]

        if my_hero is not None:
            enemy_heroes.sort(key=lambda unit: self._distance(my_hero, unit))
            enemy_soldiers.sort(key=lambda unit: self._distance(my_hero, unit))
            ally_soldiers.sort(key=lambda unit: self._distance(my_hero, unit))
            enemy_towers.sort(key=lambda unit: self._distance(my_hero, unit))

        return my_hero, my_camp, enemy_heroes, enemy_soldiers, ally_soldiers, enemy_towers

    def _button_legal(self, observation, button):
        legal_action = observation.get("legal_action", [])
        return len(legal_action) > button and bool(legal_action[button])

    def _target_legal(self, observation, button, target):
        legal_action = observation.get("legal_action", [])
        top_size, target_size = self.label_size_list[0], self.label_size_list[-1]
        if len(legal_action) < top_size + target_size * top_size:
            return True
        target_block = np.array(legal_action[-target_size * top_size :], dtype=np.float32).reshape(top_size, target_size)
        return 0 <= button < top_size and 0 <= target < target_size and bool(target_block[button][target])

    def _skill_usable(self, hero, button):
        if button == NORMAL_ATTACK_BUTTON:
            return True
        slot_name = f"SLOT_SKILL_{button - 3}"
        for slot in hero.get("skill_state", {}).get("slot_states", []):
            slot_type = self._get(slot, "slot_type", "slotType", default="")
            if slot_type == slot_name or slot_type == button - 3:
                return bool(self._get(slot, "usable", default=False))
        return True

    def _button_range(self, hero, button):
        attack_range = float(self._get(hero, "attack_range", "attackRange", default=6500) or 6500)
        if button == NORMAL_ATTACK_BUTTON:
            return attack_range
        hero_id = self._get(hero, "config_id", "configId", default=0)
        if hero_id in HERO_SKILL_RANGE and button in HERO_SKILL_RANGE[hero_id]:
            return float(HERO_SKILL_RANGE[hero_id][button])
        return attack_range * DEFAULT_SKILL_RANGE_SCALE.get(button, 1.0)

    def _enemies_in_button_range(self, hero, units, button):
        cast_range = self._button_range(hero, button)
        return [unit for unit in units if self._distance(hero, unit) <= cast_range]

    def _soldier_target_index(self, soldier, enemy_soldiers):
        for index, candidate in enumerate(enemy_soldiers[:4]):
            if candidate is soldier:
                return TARGET_ENEMY_SOLDIER_START + index
        return TARGET_ENEMY_SOLDIER_START

    def _direction_16x16(self, origin, target):
        delta = self._position(target) - self._position(origin)
        max_abs = max(float(np.max(np.abs(delta))), 1.0)
        vec = np.ceil(delta / max_abs * 7).astype(np.int32) + np.array([8, 8], dtype=np.int32)
        return [int(np.clip(vec[0], 0, 15)), int(np.clip(vec[1], 0, 15))]

    def _apply_sub_action_mask(self, observation, action):
        mask_map = observation.get("sub_action_mask", {})
        button = int(action[0])
        mask = mask_map.get(str(button), mask_map.get(button, [1, 1, 1, 1, 1, 1]))
        return (np.array(action, dtype=np.int32) * np.array(mask, dtype=np.int32)).astype(np.int32).tolist()

    def _build_prior_attack(self, observation, hero, button, target, target_index):
        if not self._button_legal(observation, button):
            return None
        if not self._skill_usable(hero, button):
            return None
        if not self._target_legal(observation, button, target_index):
            return None
        if self._distance(hero, target) > self._button_range(hero, button):
            return None
        sx, sz = self._direction_16x16(hero, target)
        return self._apply_sub_action_mask(observation, [button, 0, 0, sx, sz, target_index])

    def _model_attack_is_allowed(self, observation, hero, action, enemy_heroes, enemy_soldiers):
        button, target_index = action[0], action[5]
        if button not in (NORMAL_ATTACK_BUTTON, *SKILL_BUTTONS):
            return False
        if not self._button_legal(observation, button) or not self._skill_usable(hero, button):
            return False
        if target_index == TARGET_ENEMY_HERO and enemy_heroes:
            target = enemy_heroes[0]
        elif TARGET_ENEMY_SOLDIER_START <= target_index <= TARGET_ENEMY_SOLDIER_END:
            soldier_index = target_index - TARGET_ENEMY_SOLDIER_START
            if soldier_index >= len(enemy_soldiers):
                return False
            target = enemy_soldiers[soldier_index]
        else:
            return False
        return self._target_legal(observation, button, target_index) and self._distance(hero, target) <= self._button_range(hero, button)

    def _tower_blocks_position(self, position, enemy_tower, ally_soldiers):
        tower_range = float(self._get(enemy_tower, "attack_range", "attackRange", default=0) or 0)
        if tower_range <= 0:
            return False
        tower_pos = self._position(enemy_tower)
        if float(np.linalg.norm(position - tower_pos)) > tower_range:
            return False
        return not any(float(np.linalg.norm(self._position(soldier) - tower_pos)) <= tower_range for soldier in ally_soldiers)

    def _move_toward(self, observation, hero, target_pos, ally_soldiers, enemy_towers):
        origin = self._position(hero)
        target_pos = np.array(target_pos, dtype=np.float32)
        for tower in enemy_towers:
            if self._tower_blocks_position(target_pos, tower, ally_soldiers):
                target_pos = self._position(ally_soldiers[0]) if ally_soldiers else origin - (self._position(tower) - origin)
                break
        target = {"location": {"x": float(target_pos[0]), "z": float(target_pos[1])}}
        mx, mz = self._direction_16x16(hero, target)
        return self._apply_sub_action_mask(observation, [MOVE_BUTTON, mx, mz, 0, 0, TARGET_NONE])

    def _apply_action_prior(self, observation, model_action):
        hero, my_camp, enemy_heroes, enemy_soldiers, ally_soldiers, enemy_towers = self._split_prior_units(observation)
        if hero is None:
            return list(NONE_ACTION)

        all_enemies = enemy_heroes + enemy_soldiers
        if all_enemies:
            if self._model_attack_is_allowed(observation, hero, model_action, enemy_heroes, enemy_soldiers):
                if model_action[5] == TARGET_ENEMY_HERO:
                    target = enemy_heroes[0]
                else:
                    target = enemy_soldiers[model_action[5] - TARGET_ENEMY_SOLDIER_START]
                model_action[3], model_action[4] = self._direction_16x16(hero, target)
                return self._apply_sub_action_mask(observation, model_action)

            for button in [6, 5, 4, 3]:
                targets = self._enemies_in_button_range(hero, enemy_heroes, button)
                if targets:
                    action = self._build_prior_attack(observation, hero, button, targets[0], TARGET_ENEMY_HERO)
                    if action is not None:
                        return action

            for button in [4, 3, 5, 6]:
                targets = self._enemies_in_button_range(hero, enemy_soldiers, button)
                if targets:
                    target = targets[0]
                    target_index = self._soldier_target_index(target, enemy_soldiers)
                    action = self._build_prior_attack(observation, hero, button, target, target_index)
                    if action is not None:
                        return action

            nearest_enemy = min(all_enemies, key=lambda unit: self._distance(hero, unit))
            return self._move_toward(observation, hero, self._position(nearest_enemy), ally_soldiers, enemy_towers)

        if enemy_towers and ally_soldiers:
            return self._move_toward(observation, hero, self._position(ally_soldiers[0]), ally_soldiers, enemy_towers)

        enemy_x = 24000.0 if my_camp == 0 else -24000.0
        return self._move_toward(observation, hero, [enemy_x, 0.0], ally_soldiers, enemy_towers)

    def learn(self, list_sample_data):
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        # To save the model, it can consist of multiple files, and it is important to ensure that
        #  each filename includes the "model.ckpt-id" field.
        # 保存模型, 可以是多个文件, 需要确保每个文件名里包括了model.ckpt-id字段
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        torch.save(self.model.state_dict(), model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        # When loading the model, you can load multiple files, and it is important to ensure that
        # each filename matches the one used during the save_model process.
        # 加载模型, 可以加载多个文件, 注意每个文件名需要和save_model时保持一致
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        if self.cur_model_name == model_file_path:
            self.logger.info(f"current model is {model_file_path}, so skip load model")
        else:
            self.model.load_state_dict(
                torch.load(
                    model_file_path,
                    map_location=self.device,
                )
            )
            self.cur_model_name = model_file_path
            self.logger.info(f"load model {model_file_path} successfully")

    def load_opponent_agent(self, id="1"):
        # Framework provides loading opponent agent function, no need to implement function content
        # 框架提供的加载对手模型功能，无需实现函数内容
        pass

    def update_status(self, obs_data, act_data):
        self.obs_data = obs_data
        self.act_data = act_data
        self.lstm_cell = act_data.lstm_cell
        self.lstm_hidden = act_data.lstm_hidden

    def _sample_masked_action(self, logits, legal_action):
        """
        Sample actions from predicted logits and legal actions
        return: probability, stochastic and deterministic actions with additional list
        """
        """
        从预测的logits和合法动作中采样动作
        返回：以列表形式概率、随机和确定性动作
        """

        prob_list = []
        d_prob_list = []
        action_list = []
        d_action_list = []
        label_split_size = [sum(self.label_size_list[: index + 1]) for index in range(len(self.label_size_list))]
        legal_actions = np.split(legal_action, label_split_size[:-1])
        logits_split = np.split(logits, label_split_size[:-1])
        for index in range(0, len(self.label_size_list) - 1):
            probs = self._legal_soft_max(logits_split[index], legal_actions[index])
            prob_list += list(probs)
            d_prob_list += list(probs)
            sample_action = self._legal_sample(probs, use_max=False)
            action_list.append(sample_action)
            d_action = self._legal_sample(probs, use_max=True)
            d_action_list.append(d_action)

        # deals with the last prediction, target
        # 处理最后的预测，目标
        index = len(self.label_size_list) - 1
        target_legal_action_o = np.reshape(
            legal_actions[index],
            [
                self.legal_action_size[0],
                self.legal_action_size[-1] // self.legal_action_size[0],
            ],
        )
        one_hot_actions = np.eye(self.label_size_list[0])[action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action = np.sum(target_legal_action_o * one_hot_actions, axis=0)

        legal_actions[index] = target_legal_action
        probs = self._legal_soft_max(logits_split[-1], target_legal_action)
        prob_list += list(probs)
        sample_action = self._legal_sample(probs, use_max=False)
        action_list.append(sample_action)

        one_hot_actions = np.eye(self.label_size_list[0])[d_action_list[0]]
        one_hot_actions = np.reshape(one_hot_actions, [self.label_size_list[0], 1])
        target_legal_action_d = np.sum(target_legal_action_o * one_hot_actions, axis=0)

        probs = self._legal_soft_max(logits_split[-1], target_legal_action_d)
        d_prob_list += list(probs)

        d_action = self._legal_sample(probs, use_max=True)
        d_action_list.append(d_action)

        return [prob_list], [d_prob_list], action_list, d_action_list

    def _legal_soft_max(self, input_hidden, legal_action):
        _lsm_const_w, _lsm_const_e = 1e20, 1e-5
        _lsm_const_e = 0.00001

        tmp = input_hidden - _lsm_const_w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_lsm_const_w, 1)
        tmp = (np.exp(tmp) + _lsm_const_e) * legal_action
        probs = tmp / np.sum(tmp, keepdims=True)
        return probs

    def _legal_sample(self, probs, legal_action=None, use_max=False):
        # Sample with probability, input probs should be 1D array
        # 根据概率采样，输入的probs应该是一维数组
        if use_max:
            return np.argmax(probs)

        return np.argmax(np.random.multinomial(1, probs, size=1))
