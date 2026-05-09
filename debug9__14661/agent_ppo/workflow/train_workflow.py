#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import os
import sys
import time
import random
from agent_ppo.feature.definition import (
    sample_process,
    build_frame,
    build_reward_head,
    FrameCollector,
    NONE_ACTION,
    lineup_iterator_roundrobin_camp_heroes,
)
from agent_ppo.conf.conf import GameConfig
from agent_ppo.debug.buff_probe_agent import BuffProbeAgent
from agent_ppo.debug.buff_tracker import BuffTracker
from agent_ppo.workflow.env_conf_manager import EnvConfManager
from tools.model_pool_utils import get_valid_model_pool
from tools.metrics_utils import get_training_metrics
from common_python.utils.workflow_disaster_recovery import handle_disaster_recovery


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    # Whether the agent is training, corresponding to do_predicts
    # 智能体是否进行训练
    do_learns = [True, True]
    last_save_model_time = time.time()

    # Create environment configuration manager instance
    # 创建对局配置管理器实例
    env_conf_manager = EnvConfManager(
        config_path="agent_ppo/conf/train_env_conf.toml",
        logger=logger,
    )

    # Lineup iterator (112:Luban, 133:DiRenjie)
    # 阵容迭代器 (112:鲁班， 133:狄仁杰)
    lineup_iterator = lineup_iterator_roundrobin_camp_heroes([112, 133])

    # Create EpisodeRunner instance
    # 创建 EpisodeRunner 实例
    episode_runner = EpisodeRunner(
        env=envs[0],
        agents=agents,
        logger=logger,
        monitor=monitor,
        env_conf_manager=env_conf_manager,
        lineup_iterator=lineup_iterator,
    )

    while True:
        # Run episodes and collect data
        # 运行对局并收集数据
        for g_data in episode_runner.run_episodes():
            for index, (d_learn, agent) in enumerate(zip(do_learns, agents)):
                if d_learn and len(g_data[index]) > 0:
                    # The learner trains in a while true loop, here learn actually sends samples
                    # learner 采用 while true 训练，此处 learn 实际为发送样本
                    agent.send_sample_data(g_data[index])
            g_data.clear()

            now = time.time()
            if now - last_save_model_time > GameConfig.MODEL_SAVE_INTERVAL:
                agents[0].save_model()
                last_save_model_time = now


class EpisodeRunner:
    def __init__(self, env, agents, logger, monitor, env_conf_manager, lineup_iterator):
        self.env = env
        self.agents = agents
        self.logger = logger
        self.monitor = monitor
        self.env_conf_manager = env_conf_manager
        self.lineup_iterator = lineup_iterator
        self.agent_num = len(agents)
        self.episode_cnt = 0
        self.predict_success_count = 0
        self.load_model_success_count = 0
        self.last_report_monitor_time = 0
        self.last_report_train_reward_monitor_time = 0
        self.buff_tracker = BuffTracker(logger) if GameConfig.DEBUG_COLLECT_BUFFS else None
        self.buff_probe_agents = [BuffProbeAgent(), BuffProbeAgent()] if GameConfig.DEBUG_BUFF_USE_SCRIPTED_AGENT else None
        self.agent_has_valid_reset = [False] * self.agent_num

    def _build_reward_sum_dict(self):
        reward_sum_dict = {"reward_sum": [0] * self.agent_num}
        for reward_name in GameConfig.REWARD_WEIGHT_DICT:
            reward_sum_dict[f"{reward_name}_weight"] = [0] * self.agent_num
        return reward_sum_dict

    @staticmethod
    def _valid_side_observation(obs):
        frame_state = obs.get("frame_state", {}) if isinstance(obs, dict) else {}
        return bool(
            frame_state
            and frame_state.get("hero_states")
            and frame_state.get("npc_states")
            and obs.get("legal_action")
        )

    @staticmethod
    def _normalize_env_action(action):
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

    def _normalize_env_actions(self, actions):
        return [self._normalize_env_action(action) for action in actions]

    def _ensure_agent_valid_reset(self, index, obs):
        if not self._valid_side_observation(obs):
            return False
        agent = self.agents[index]
        if not self.agent_has_valid_reset[index] or agent.player_id != obs.get("player_id"):
            agent.reset(obs)
            self.agent_has_valid_reset[index] = True
        return True

    def _extract_env_metrics(self, obs, frame_no, truncated):
        frame_state = obs.get("frame_state", {})
        player_id = obs.get("player_id")
        main_hero, enemy_hero = None, None
        for hero in frame_state.get("hero_states", []):
            if hero.get("runtime_id") == player_id or hero.get("player_id") == player_id:
                main_hero = hero
            else:
                enemy_hero = hero

        metrics = {"frame": frame_no}
        if main_hero is None or enemy_hero is None:
            return metrics

        main_camp = main_hero.get("camp")
        self_tower_hp = 0.0
        enemy_tower_hp = 0.0
        for npc in frame_state.get("npc_states", []):
            if npc.get("sub_type") not in (21, "ACTOR_SUB_TOWER"):
                continue
            hp_rate = npc.get("hp", 0) / max(npc.get("max_hp", 1), 1)
            if npc.get("camp") == main_camp:
                self_tower_hp = hp_rate
            else:
                enemy_tower_hp = hp_rate

        metrics.update(
            {
                "kill": main_hero.get("killCnt", main_hero.get("kill_cnt", 0)),
                "death": main_hero.get("deadCnt", main_hero.get("dead_cnt", 0)),
                "self_tower_hp": round(self_tower_hp, 4),
                "enemy_tower_hp": round(enemy_tower_hp, 4),
                "money_per_frame": round(
                    main_hero.get("moneyCnt", main_hero.get("money_cnt", 0)) / max(frame_no, 1), 4
                ),
                "hurt_by_hero": round(
                    main_hero.get("totalBeHurtByHero", main_hero.get("total_be_hurt_by_hero", 0)) / max(frame_no, 1),
                    4,
                ),
                "hurt_to_hero": round(
                    main_hero.get("totalHurtToHero", main_hero.get("total_hurt_to_hero", 0)) / max(frame_no, 1),
                    4,
                ),
                "win": obs.get("win", 0),
                "win_rate": 0.0 if truncated else float(obs.get("win", 0)),
            }
        )
        return metrics

    def _build_reward_monitor_payload(self, reward_sum_dict, side):
        name_map = {
            "reward_sum": "rw_total",
            "hp_point_weight": "rw_hp",
            "tower_hp_point_weight": "rw_tower",
            "money_weight": "rw_money",
            "exp_weight": "rw_exp",
            "ep_rate_weight": "rw_ep",
            "death_weight": "rw_death",
            "kill_weight": "rw_kill",
            "last_hit_weight": "rw_last",
            "forward_weight": "rw_fwd",
            "lane_position_weight": "rw_lane",
            "stuck_off_lane_weight": "rw_stuck",
            "home_camping_weight": "rw_home",
            "multi_source_damage_weight": "rw_msdmg",
            "poke_out_of_range_weight": "rw_poke",
            "enhanced_multi_hit_weight": "rw_emhit",
            "enhanced_hit_hero_weight": "rw_ehero",
            "follow_moving_wave_weight": "rw_wave",
            "first_hit_hero_weight": "rw_first",
            "grass_ambush_weight": "rw_ambush",
            "river_crab_kill_weight": "rw_crab",
        }
        payload = {}
        for source_key, target_key in name_map.items():
            if source_key in reward_sum_dict:
                payload[target_key] = round(reward_sum_dict[source_key][side], 4)
        return payload

    def _call_init_config(self, usr_conf):
        """Call init_config on both agents to get summoner skill selections,
        then inject the results into usr_conf.
        调用双方 agent 的 init_config 获取召唤师技能选择，并注入 usr_conf。
        """
        blue_hero_ids, red_hero_ids = EnvConfManager.extract_hero_ids_from_usr_conf(usr_conf)

        # camp_keys[i] is the camp key for agents[i] based on monitor_side
        # monitor_side 的 agent 对应 blue/red 取决于 monitor_side 配置
        monitor_side = self.env_conf_manager.get_monitor_side()
        camp_keys = ["blue_camp", "red_camp"]

        for agent_idx, agent in enumerate(self.agents):
            # Determine which camp this agent controls
            # 确定该 agent 控制哪个阵营
            if agent_idx == 0:
                my_hero_ids = blue_hero_ids
                opponent_hero_ids = red_hero_ids
                camp_key = camp_keys[0]
            else:
                my_hero_ids = red_hero_ids
                opponent_hero_ids = blue_hero_ids
                camp_key = camp_keys[1]

            config_data = {
                "my_camp": camp_key,
                "my_heroes": my_hero_ids,
                "opponent_heroes": opponent_hero_ids,
            }

            select_skills = agent.init_config(config_data)
            EnvConfManager.inject_select_skills(usr_conf, camp_key, select_skills)
            self.logger.info(
                f"Agent[{agent_idx}] init_config: camp={camp_key}, select_skills={select_skills}"
            )

    def run_episodes(self):
        # Single environment process
        # 单局流程
        while True:
            if GameConfig.DEBUG_COLLECT_BUFFS and self.episode_cnt >= GameConfig.DEBUG_BUFF_MAX_EPISODES:
                self.buff_tracker.dump(GameConfig.DEBUG_BUFF_OUTPUT_PATH)
                raise SystemExit("buff collection completed")

            # Retrieving training metrics
            # 获取训练中的指标
            training_metrics = get_training_metrics()
            if training_metrics:
                for key, value in training_metrics.items():
                    if key == "env":
                        for env_key, env_value in value.items():
                            self.logger.info(f"training_metrics {key} {env_key} is {env_value}")
                    else:
                        self.logger.info(f"training_metrics {key} is {value}")

            # Update environment configuration
            # Can use a list of length 2 to pass in the lineup id of the current game
            # 更新对局配置, 可以用长度为2的列表传入当前对局的阵容id
            lineup = next(self.lineup_iterator)
            usr_conf, is_eval, monitor_side = self.env_conf_manager.update_config(lineup)

            # Call init_config on agents to get summoner skill selections
            # 调用 agent 的 init_config 获取召唤师技能选择，注入 usr_conf
            self._call_init_config(usr_conf)

            # Start a new environment
            # 启动新对局，返回初始环境状态

            env_obs = self.env.reset(usr_conf=usr_conf)
            # Disaster recovery
            # 容灾
            if handle_disaster_recovery(env_obs, self.logger):
                break

            observation = env_obs["observation"]
            extra_info = env_obs["extra_info"]
            if self.buff_tracker is not None:
                for side_obs in observation.values():
                    self.buff_tracker.observe_frame_state(side_obs.get("frame_state"), env_obs.get("frame_no"))

            # Reset agents
            # 重置智能体
            self.reset_agents(observation)

            # Reset environment frame collector
            # 重置环境帧收集器
            frame_collector = FrameCollector(self.agent_num)

            # Game variables
            # 对局变量
            self.episode_cnt += 1
            frame_no = 0
            reward_sum_dict = self._build_reward_sum_dict()
            is_train_test = os.environ.get("is_train_test", "False").lower() == "true"
            self.logger.info(f"Episode {self.episode_cnt} start, usr_conf is {usr_conf}")

            # Reward initialization
            # 回报初始化
            for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                if do_sample and self._ensure_agent_valid_reset(i, observation[str(i)]):
                    reward = agent.reward_manager.result(observation[str(i)]["frame_state"])
                    observation[str(i)]["reward"] = reward
                    for key in reward_sum_dict:
                        reward_sum_dict[key][i] += reward.get(key, 0)

            while True:
                # Initialize the default actions. If the agent does not make a decision, env.step uses the default action.
                # 初始化默认的actions，如果智能体不进行决策，则env.step使用默认action
                actions = [list(NONE_ACTION) for _ in range(self.agent_num)]

                if self.buff_tracker is not None and self.buff_probe_agents is not None:
                    for index in range(self.agent_num):
                        actions[index] = self.buff_probe_agents[index].act(observation[str(index)])
                else:
                    for index, (do_predict, do_sample, agent) in enumerate(
                        zip(self.do_predicts, self.do_samples, self.agents)
                    ):
                        if do_predict:
                            if not self._valid_side_observation(observation[str(index)]):
                                continue
                            self._ensure_agent_valid_reset(index, observation[str(index)])
                            if not is_eval:
                                actions[index] = agent.predict(observation[str(index)])
                            else:
                                actions[index] = agent.exploit(observation[str(index)])
                            self.predict_success_count += 1

                            # Only sample when do_sample=True and is_eval=False
                            # 评估对局数据不采样，不是训练中最新模型产生的数据不采样
                            if not is_eval and do_sample:
                                if getattr(agent, "obs_data", None) is None or getattr(agent, "act_data", None) is None:
                                    self.logger.warning(
                                        f"skip sample for agent[{index}] because predict did not update obs_data/act_data"
                                    )
                                    continue
                                frame = build_frame(agent, observation[str(index)])
                                frame_collector.save_frame(frame, agent_id=index)

                actions = self._normalize_env_actions(actions)

                # Step forward
                # 推进环境到下一帧，得到新的状态
                env_reward, env_obs = self.env.step(actions)
                # Disaster recovery
                # 容灾
                if handle_disaster_recovery(env_obs, self.logger):
                    break

                frame_no = env_obs["frame_no"]
                observation = env_obs["observation"]
                # print(env_obs['observation']['0'])
                extra_info = env_obs["extra_info"]
                terminated = env_obs["terminated"]
                truncated = env_obs["truncated"]
                if self.buff_tracker is not None:
                    for side_obs in observation.values():
                        self.buff_tracker.observe_frame_state(side_obs.get("frame_state"), frame_no)

                # Reward generation
                # 计算回报，作为当前环境状态observation的一部分
                for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                    if do_sample and self._ensure_agent_valid_reset(i, observation[str(i)]):
                        reward = agent.reward_manager.result(observation[str(i)]["frame_state"])
                        observation[str(i)]["reward"] = reward
                        for key in reward_sum_dict:
                            reward_sum_dict[key][i] += reward.get(key, 0)

                now = time.time()
                if self.monitor and now - self.last_report_monitor_time >= 60:
                    self.monitor.put_data(
                        {
                            os.getpid(): {
                                "actor_predict_succ_cnt": self.predict_success_count,
                                "actor_load_last_model_succ_cnt": self.load_model_success_count,
                            }
                        }
                    )
                    self.last_report_monitor_time = now

                # Normal end or timeout exit, run train_test will exit early
                # 正常结束或超时退出，运行train_test时会提前退出
                train_test_frame_limit = (
                    GameConfig.DEBUG_BUFF_TRAIN_TEST_FRAME_LIMIT if self.buff_tracker is not None else 1000
                )
                is_gameover = terminated or truncated or (is_train_test and frame_no >= train_test_frame_limit)
                if is_gameover:
                    self.logger.info(
                        f"episode_{self.episode_cnt} terminated in fno_{frame_no}, truncated:{truncated}, eval:{is_eval}, reward_sum:{reward_sum_dict['reward_sum'][monitor_side]}"
                    )
                    # Reward for saving the last state of the environment
                    # 保存环境最后状态的reward
                    for i, (do_sample, agent) in enumerate(zip(self.do_samples, self.agents)):
                        if not is_eval and do_sample and "reward" in observation[str(i)]:
                            frame_collector.save_last_frame(
                                agent_id=i,
                                reward=observation[str(i)]["reward"]["reward_sum"],
                                reward_head=build_reward_head(observation[str(i)]["reward"]),
                            )

                    now = time.time()
                    if self.monitor and is_eval:
                        monitor_obs = observation[str(monitor_side)]
                        monitor_payload = {
                            "episode_cnt": self.episode_cnt,
                            "reward": round(reward_sum_dict["reward_sum"][monitor_side], 2),
                        }
                        monitor_payload.update(self._build_reward_monitor_payload(reward_sum_dict, monitor_side))
                        monitor_payload.update(self._extract_env_metrics(monitor_obs, frame_no, truncated))
                        self.monitor.put_data(
                            {
                                os.getpid(): monitor_payload
                            }
                        )
                    if self.monitor and not is_eval and now - self.last_report_train_reward_monitor_time >= 60:
                        for i, do_sample in enumerate(self.do_samples):
                            if do_sample:
                                monitor_payload = {"episode_cnt": self.episode_cnt}
                                monitor_payload.update(self._build_reward_monitor_payload(reward_sum_dict, i))
                                monitor_payload.update(self._extract_env_metrics(observation[str(i)], frame_no, truncated))
                                self.monitor.put_data(
                                    {
                                        os.getpid(): monitor_payload
                                    }
                                )
                                break
                        self.last_report_train_reward_monitor_time = now

                    # Sample process
                    # 进行样本处理，准备训练
                    if len(frame_collector) > 0 and not is_eval:
                        list_agents_samples = sample_process(frame_collector)
                        yield list_agents_samples
                    break

    def reset_agents(self, observation):
        opponent_agent = self.env_conf_manager.get_opponent_agent()
        monitor_side = self.env_conf_manager.get_monitor_side()
        is_train_test = os.environ.get("is_train_test", "False").lower() == "true"

        # The 'do_predicts' specifies which agents are to perform model predictions.
        # do_predicts 指定哪些智能体要进行模型预测
        # The 'do_samples' specifies which agents are to perform training sampling.
        # do_samples 指定哪些智能体要进行训练采样
        self.do_predicts = [True, True]
        self.do_samples = [True, True]
        self.agent_has_valid_reset = [False] * self.agent_num

        # Load model according to the configuration
        # 根据对局配置加载模型
        for i, agent in enumerate(self.agents):
            # Report the latest model in the training camp to the monitor
            # 训练中最新模型所在阵营上报监控
            if i == monitor_side:
                # monitor_side uses the latest model
                # monitor_side 使用最新模型
                agent.load_model(id="latest")
            else:
                if opponent_agent == "common_ai":
                    # common_ai does not need to load a model, no need to predict
                    # 如果对手是 common_ai 则不需要加载模型, 也不需要进行预测
                    self.do_predicts[i] = False
                    self.do_samples[i] = False
                elif opponent_agent == "selfplay":
                    # Training model, "latest" - latest model, "random" - random model from the model pool
                    # 加载训练过的模型，可以选择最新模型，也可以选择随机模型 "latest" - 最新模型, "random" - 模型池中随机模型
                    agent.load_model(id="latest")
                    self.load_model_success_count += 1
                    self.do_samples[i] = False
                else:
                    # Opponent model, model_id is checked from kaiwu.json
                    # 选择kaiwu.json中设置的对手模型, model_id 即 opponent_agent，必须设置正确否则报错
                    eval_candidate_model = get_valid_model_pool(self.logger)
                    if int(opponent_agent) not in eval_candidate_model:
                        raise Exception(f"opponent_agent model_id {opponent_agent} not in {eval_candidate_model}")
                    else:
                        if is_train_test:
                            # Run train_test, cannot get opponent agent, so replace with latest model
                            # 运行 train_test 时, 无法获取到对手模型，因此将替换为最新模型
                            self.logger.info(f"Run train_test, cannot get opponent agent, so replace with latest model")
                            agent.load_model(id="latest")
                        else:
                            agent.load_opponent_agent(id=opponent_agent)
                        self.do_samples[i] = False
            # Reset agent
            # 重置agent
            agent.reset(observation[str(i)])
