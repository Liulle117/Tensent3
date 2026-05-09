#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

import random

try:
    from tools.train_env_conf_validate import read_usr_conf
except ModuleNotFoundError:
    from common_python.utils.train_env_conf_validate import read_usr_conf


class EnvConfManager:
    def __init__(self, config_path, logger):
        self.config_path = config_path
        self.logger = logger
        self.usr_conf = None
        self.episode_cnt = 0
        self.eval_interval = 0
        self.default_opponent_agent = None
        self.auto_switch_monitor_side = False
        self.monitor_side = 0

        self.train_opponent_types = []
        self.train_opponent_probs = []
        self.eval_opponent_types = []
        self.eval_rotation_index = 0

        self.initialize()

    def initialize(self):
        self.usr_conf = read_usr_conf(self.config_path, self.logger)
        if self.usr_conf is None:
            raise ValueError("usr_conf is None, please check the configuration file")

        episode_conf = self.usr_conf["episode"]
        monitor_conf = self.usr_conf["monitor"]

        self.eval_interval = episode_conf["eval_interval"]
        self.default_opponent_agent = episode_conf["opponent_agent"]
        self.auto_switch_monitor_side = monitor_conf["auto_switch_monitor_side"]
        self.monitor_side = monitor_conf["monitor_side"]

        self.train_opponent_types = episode_conf.get("train_opponent_types", [self.default_opponent_agent])
        self.train_opponent_probs = episode_conf.get("train_opponent_probs", [])
        self.eval_opponent_types = episode_conf.get(
            "eval_opponent_types",
            [episode_conf.get("eval_opponent_type", "common_ai")],
        )

        if not self.train_opponent_types:
            self.train_opponent_types = [self.default_opponent_agent]
        if self.train_opponent_probs and len(self.train_opponent_probs) != len(self.train_opponent_types):
            raise ValueError("train_opponent_probs length must match train_opponent_types")
        if not self.eval_opponent_types:
            self.eval_opponent_types = [episode_conf.get("eval_opponent_type", "common_ai")]

    def get_current_config(self):
        return self.usr_conf

    def get_monitor_side(self):
        return self.monitor_side

    def get_opponent_agent(self):
        return self.usr_conf["episode"]["opponent_agent"]

    def _pick_train_opponent(self):
        if not self.train_opponent_probs:
            return random.choice(self.train_opponent_types)
        return random.choices(self.train_opponent_types, weights=self.train_opponent_probs, k=1)[0]

    def _pick_eval_opponent(self):
        opponent = self.eval_opponent_types[self.eval_rotation_index % len(self.eval_opponent_types)]
        self.eval_rotation_index += 1
        return opponent

    def update_config(self, lineup=None):
        if lineup:
            if len(lineup) == 2 and all(isinstance(hero_id, int) for hero_id in lineup[:2]):
                self.usr_conf["lineups"]["blue_camp"][0]["hero_id"] = lineup[0]
                self.usr_conf["lineups"]["red_camp"][0]["hero_id"] = lineup[1]
            else:
                raise ValueError("Invalid lineup format, expected list of 2 integers")

        if self.auto_switch_monitor_side:
            self.monitor_side = 1 - self.monitor_side
        self.usr_conf["monitor"]["monitor_side"] = self.monitor_side

        is_eval = self.eval_interval > 0 and (self.episode_cnt + 1) % self.eval_interval == 0
        if is_eval:
            opponent_agent = self._pick_eval_opponent()
            self.usr_conf["episode"]["eval_opponent_type"] = opponent_agent
        else:
            opponent_agent = self._pick_train_opponent()

        self.usr_conf["episode"]["opponent_agent"] = opponent_agent
        self.episode_cnt += 1
        return self.get_current_config(), is_eval, self.get_monitor_side()

    @staticmethod
    def extract_hero_ids_from_usr_conf(usr_conf):
        blue = [hero["hero_id"] for hero in usr_conf["lineups"]["blue_camp"]]
        red = [hero["hero_id"] for hero in usr_conf["lineups"]["red_camp"]]
        return blue, red

    @staticmethod
    def inject_select_skills(usr_conf, camp_key, select_skills):
        for hero in usr_conf["lineups"][camp_key]:
            hero_id = hero["hero_id"]
            if hero_id in select_skills:
                hero["select_skill"] = select_skills[hero_id]
                hero["skill_id"] = select_skills[hero_id]
