#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Feature entrypoint backed by the "others" observation builder.
"""

from agent_ppo.feature.obs_builder import ObsBuilder
from agent_ppo.feature.unpack_state_dict import Info


class FeatureProcess:
    def __init__(self, camp):
        self.camp = camp
        self.obs_builder = ObsBuilder()

    def reset(self, camp):
        self.camp = camp
        self.obs_builder.reset()

    def process_feature(self, observation):
        info = Info(observation)
        return self.obs_builder.build_observation(info)
