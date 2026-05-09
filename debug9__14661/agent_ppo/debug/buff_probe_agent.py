#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Minimal scripted agent for buff discovery.
It moves toward the lane center, then tries to cast skills once each and
falls back to normal attack, so buff/mark effects become visible.
"""

import math
import numpy as np


NO_ACTION = [0, 15, 15, 15, 15, 0]


class BuffProbeAgent:
    def __init__(self):
        self.last_button_frame = {}

    def act(self, observation):
        frame_state = observation.get("frame_state", {})
        if not frame_state or "frame_no" not in frame_state or not frame_state.get("hero_states"):
            return list(NO_ACTION)

        frame_no = frame_state["frame_no"]
        if frame_no < 300:
            return self.move_target(observation, 0, 0)

        # Cycle through normal attack, hero skills, recover/summoner/back buttons.
        # Repeated casts are needed because many buffs only appear on hit or after cooldown.
        for button in self._button_cycle(frame_no):
            if button == 3 and self.normal_attack(observation):
                return self.action
            if button >= 4 and self.use_button(observation, button):
                return self.action

        if self.normal_attack(observation):
            return self.action

        return self.move_target(observation, 0, 0)

    def _get_main_hero(self, observation):
        player_id = observation["player_id"]
        hero_states = observation.get("frame_state", {}).get("hero_states", [])
        for hero in hero_states:
            if hero.get("runtime_id") == player_id or hero.get("player_id") == player_id:
                return hero
        return hero_states[0] if hero_states else None

    def move_target(self, observation, x, z):
        hero = self._get_main_hero(observation)
        if hero is None:
            return list(NO_ACTION)
        location = hero.get("location", {})
        now = np.array([location.get("x", 0), location.get("z", 0)], np.float32)
        target = np.array([x, z], np.float32)
        delta = self.delta_action_16x16(now, target)
        self.action = [2, int(delta[0]), int(delta[1]), 0, 0, 0]
        return self.action

    def normal_attack(self, observation):
        legal_action = observation["legal_action"]
        if len(legal_action) <= 3 or not legal_action[3]:
            return False
        self.action = [3, 0, 0, 0, 0, 1]
        return True

    def use_button(self, observation, button):
        frame_no = observation.get("frame_state", {}).get("frame_no", 0)
        if frame_no - self.last_button_frame.get(button, -9999) < 30:
            return False

        legal_action = observation["legal_action"]
        if len(legal_action) <= button or not legal_action[button]:
            return False

        target = self._first_legal_target(observation, button)
        mask = observation["sub_action_mask"].get(str(button), [1, 1, 1, 1, 1, 1])
        action = np.array([button, 0, 0, 1, 1, target], np.int32) * np.array(mask, np.int32)
        self.action = action.tolist()
        self.last_button_frame[button] = frame_no
        return True

    @staticmethod
    def _button_cycle(frame_no):
        buttons = [3, 4, 5, 6, 7, 8, 9]
        offset = (frame_no // 10) % len(buttons)
        return buttons[offset:] + buttons[:offset]

    @staticmethod
    def _first_legal_target(observation, button):
        legal_action = observation["legal_action"]
        target_size = 9
        top_size = 12
        target_block = np.array(legal_action[-target_size * top_size :], np.float32).reshape(top_size, target_size)
        row = target_block[button]
        legal_indices = np.argwhere(row > 0).reshape(-1)
        if len(legal_indices) == 0:
            return 0
        return int(legal_indices[0])

    @staticmethod
    def delta_action_16x16(center, target):
        delta = target - center
        max_abs = max(float(np.max(np.abs(delta))), 1.0)
        return np.ceil(delta / max_abs * 7).astype(np.int32) + [8, 8]
