#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
PPO configuration for the 2026 HOK 1v1 environment.
"""

import os


class GameConfig:
    REWARD_WEIGHT_DICT = {
        "hp_point": 2.0,
        "tower_hp_point": 10.0,
        "money": 4e-3,
        "exp": 4e-3,
        "ep_rate": 0,
        "death": -1.0,
        "kill": 0.6,
        "last_hit": 0.5,
        "forward": 0.15,
        "lane_position": 0.25,
        "stuck_off_lane": -0.08,
        "home_camping": -0.35,
        "multi_source_damage": -0.35,
        "poke_out_of_range": 0.8,
        "enhanced_multi_hit": 0.35,
        "enhanced_hit_hero": 0.6,
        "follow_moving_wave": 0.12,
        "first_hit_hero": 1.0,
        "grass_ambush": 0.08,
        "river_crab_kill": 0.4,
    }
    REMOVE_FORWARD_AFTER = None
    TIME_SCALE_ARG = 8000
    REWARD_WITHOUT_TIME_SCALE = set()
    MODEL_SAVE_INTERVAL = 1800
    VALUE_REWARD_KEYS = [list(REWARD_WEIGHT_DICT.keys())]

    # Debug switches for buff/mark discovery. These are disabled by default and
    # only affect workflow when explicitly enabled.
    DEBUG_COLLECT_BUFFS = False
    DEBUG_BUFF_USE_SCRIPTED_AGENT = os.environ.get("debug_buff_use_scripted_agent", "True").lower() == "true"
    DEBUG_BUFF_MAX_EPISODES = int(os.environ.get("debug_buff_max_episodes", "2"))
    DEBUG_BUFF_TRAIN_TEST_FRAME_LIMIT = int(os.environ.get("debug_buff_train_test_frame_limit", "3000"))
    DEBUG_BUFF_OUTPUT_PATH = os.environ.get("debug_buff_output_path", "agent_ppo/debug/buff_catalog.json")


class Args:
    RELATIVE_DISTANCE_UNIT_SIZE = 600
    RELATIVE_DISTANCE_MAX_SIZE = 24600
    DIM_RELATIVE_DISTANCE = (RELATIVE_DISTANCE_MAX_SIZE // RELATIVE_DISTANCE_UNIT_SIZE + 2) * 2 + 1

    WHOLE_DISTANCE_UNIT_SIZE = 5000
    WHOLE_DISTANCE_MAX_SIZE = int(9e4)
    DIM_WHOLE_DISTANCE = (WHOLE_DISTANCE_MAX_SIZE // WHOLE_DISTANCE_UNIT_SIZE) * 2 + 2
    DIM_DISTANCE = DIM_RELATIVE_DISTANCE + DIM_WHOLE_DISTANCE

    HP_UNIT_SIZE = 100
    HP_MAX_SIZE = 2400

    # Keep the original mark bucket layout so the observation space stays aligned with the
    # "others" implementation. Unknown marks fall into the final fallback slot.
    MARK_ID_LAYERS = {}
    DIM_MARK = sum(value + 1 for value in MARK_ID_LAYERS.values()) + 1

    DIM_UNIT = DIM_DISTANCE + HP_MAX_SIZE // HP_UNIT_SIZE + 3 + DIM_MARK + 2

    HERO_CONFIG_ID = [112, 133]
    HERO_BEHAVE = [
        "State_Dead",
        "State_Idle",
        "Direction_Move",
        "Normal_Attack",
        "State_Revive",
        "UseSkill_1",
        "UseSkill_2",
        "UseSkill_3",
    ]
    EP_UNIT_SIZE = 30
    EP_MAX_SIZE = 240
    CD_UNIT_SIZE = 1
    CD_MAX_SIZE = 10
    LEVEL_MAX = 15
    MONEY_UNIT_SIZE = 20
    MONEY_MAX_SIZE = 300

    BUFFS = [
        90015,
        90019,
        10000,
        10010,
        11001,
        11002,
        11010,
        112001,
        112044,
        112045,
        112046,
        112047,
        112048,
        112890,
        133001,
        133250,
        133260,
        801100,
        914110,
    ]
    DIM_BUFF = len(BUFFS) + 1

    # Key grass regions for 1v1 lane play. These are hand-crafted anchor areas
    # derived from the debug scripts and are used as coarse positional priors
    # for bush control rather than exact map geometry.
    GRASS_REGION_CENTERS = [
        (4000, -10000),
        (-10000, 4000),
    ]
    GRASS_REGION_RADIUS = 3500
    GRASS_REGION_ATTACH_RADIUS = 8000
    DIM_GRASS_REGION = len(GRASS_REGION_CENTERS) * 2 + 2

    DIM_HERO = (
        DIM_UNIT
        + 1
        + len(HERO_BEHAVE)
        + 1
        + EP_MAX_SIZE // EP_UNIT_SIZE
        + 2
        + (CD_MAX_SIZE // CD_UNIT_SIZE + 4) * 5
        + LEVEL_MAX
        + MONEY_MAX_SIZE // MONEY_UNIT_SIZE
        + 3
        + 1
        + DIM_GRASS_REGION
        + 2
        + DIM_BUFF
    )

    SOLDIER_MAX_NUM = 4
    SOLDIER_BEHAVE = ["State_Dead", "Attack_Path"]
    SOLDIER_CONFIG_ID = [[6801, 6804], [6800, 6803], [6802, 6805]]
    DIM_SOLDIER = DIM_UNIT + len(SOLDIER_BEHAVE) + 1 + len(SOLDIER_CONFIG_ID) + 2
    DIM_SOLDIERS = DIM_SOLDIER * SOLDIER_MAX_NUM

    RIVER_CRAB_BEHAVE = ["State_Dead", "State_Auto", "State_Revive", "State_Born"]
    DIM_RIVER_CRAB = DIM_UNIT + len(RIVER_CRAB_BEHAVE) + 1

    DIM_ORGAN = DIM_UNIT + 3 + 2

    DIM_ALL_UNITS = DIM_HERO * 2 + DIM_SOLDIERS * 2 + DIM_RIVER_CRAB + DIM_ORGAN * 2

    BULLET_MAX_NUM = 10
    BULLET_SLOT = ["SLOT_SKILL_0", "SLOT_SKILL_1", "SLOT_SKILL_2", "SLOT_SKILL_3", "SLOT_SKILL_VALID"]
    DIM_BULLET = len(BULLET_SLOT) + DIM_DISTANCE
    DIM_BULLETS = DIM_BULLET * BULLET_MAX_NUM

    DIM_ALL = DIM_ALL_UNITS + DIM_BULLETS


class DimConfig:
    DIM_OF_FEATURE = [Args.DIM_ALL]
    DIM_OF_HERO_FRD = [Args.DIM_HERO]
    DIM_OF_HERO_EMY = [Args.DIM_HERO]
    DIM_OF_SOLDIER_1_4 = [Args.DIM_SOLDIER] * 4
    DIM_OF_SOLDIER_5_8 = [Args.DIM_SOLDIER] * 4
    DIM_OF_RIVER_CRAB = [Args.DIM_RIVER_CRAB]
    DIM_OF_ORGAN_1 = [Args.DIM_ORGAN]
    DIM_OF_ORGAN_2 = [Args.DIM_ORGAN]
    DIM_OF_BULLET_1_9 = [Args.DIM_BULLET] * 9
    DIM_OF_BULLET_10 = [Args.DIM_BULLET]


class Config:
    NETWORK_NAME = "network"
    LSTM_TIME_STEPS = 16
    LSTM_UNIT_SIZE = 512
    GRU_DROPOUT = 0
    DIM_PUBLIC = 512
    VALUE_HEAD_NUM = len(GameConfig.VALUE_REWARD_KEYS)

    DATA_SPLIT_SHAPE = [
        Args.DIM_ALL + 85,
        1,
        1,
        VALUE_HEAD_NUM,
        1,
        1,
        1,
        1,
        1,
        1,
        12,
        16,
        16,
        16,
        16,
        9,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        LSTM_UNIT_SIZE,
        LSTM_UNIT_SIZE,
    ]
    SERI_VEC_SPLIT_SHAPE = [(Args.DIM_ALL,), (85,)]

    INIT_LEARNING_RATE_START = 1e-5
    TARGET_LR = 1e-5
    TARGET_STEP = 5000
    BETA_START = 0.0
    LOG_EPSILON = 1e-6

    LABEL_SIZE_LIST = [12, 16, 16, 16, 16, 9]
    IS_REINFORCE_TASK_LIST = [True, True, True, True, True, True]
    CLIP_PARAM = 0.2
    MIN_POLICY = 0.00001
    TARGET_EMBED_DIM = 32
    # Target index layout from model.target_attention:
    # 0=no target, 1=enemy hero, 2=self hero, 3-6=enemy soldiers, 7=enemy tower, 8=fallback.
    ENEMY_HERO_TARGET_INDEX = 1
    ENEMY_HERO_TARGET_LOGIT_BIAS = 1.2

    data_shapes = [
        [(Args.DIM_ALL + 85) * LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [VALUE_HEAD_NUM * LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [12 * LSTM_TIME_STEPS],
        [16 * LSTM_TIME_STEPS],
        [16 * LSTM_TIME_STEPS],
        [16 * LSTM_TIME_STEPS],
        [16 * LSTM_TIME_STEPS],
        [9 * LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_TIME_STEPS],
        [LSTM_UNIT_SIZE],
        [LSTM_UNIT_SIZE],
    ]

    LEGAL_ACTION_SIZE_LIST = LABEL_SIZE_LIST.copy()
    LEGAL_ACTION_SIZE_LIST[-1] = LEGAL_ACTION_SIZE_LIST[-1] * LEGAL_ACTION_SIZE_LIST[0]

    GAMMA = 0.995
    LAMDA = 0.95
    USE_GRAD_CLIP = True
    GRAD_CLIP_RANGE = 0.5

    SAMPLE_DIM = sum(DATA_SPLIT_SHAPE[:-2]) * LSTM_TIME_STEPS + sum(DATA_SPLIT_SHAPE[-2:])
