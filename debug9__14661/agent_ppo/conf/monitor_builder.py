#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Monitor panel configuration for PPO training.
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def _add_line_panel(monitor, name, name_en, metrics):
    panel = monitor.add_panel(name=name, name_en=name_en, type="line")
    for metric_name, expr in metrics:
        panel = panel.add_metric(metrics_name=metric_name, expr=expr)
    return panel.end_panel()


def build_monitor():
    monitor = MonitorConfigBuilder()
    config_dict = monitor.title("HOK1v1 PPO").add_group(group_name="Algorithm", group_name_en="algorithm")

    config_dict = _add_line_panel(
        config_dict,
        "Eval",
        "eval_reward",
        [
            ("reward", "round(avg(reward{}), 0.01)"),
            ("win_rate", "round(avg(win_rate{}), 0.01)"),
            ("frame", "round(avg(frame{}), 0.01)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "Loss",
        "learner_loss",
        [
            ("total_loss", "round(avg(total_loss{}), 0.01)"),
            ("value_loss", "round(avg(value_loss{}), 0.01)"),
            ("policy_loss", "round(avg(policy_loss{}), 0.01)"),
            ("entropy_loss", "round(avg(entropy_loss{}), 0.01)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "Adv",
        "adv_stats",
        [
            ("reward_mean", "round(avg(reward_mean{}), 0.0001)"),
            ("reward_std", "round(avg(reward_std{}), 0.0001)"),
            ("adv_mean", "round(avg(adv_mean{}), 0.0001)"),
            ("adv_std", "round(avg(adv_std{}), 0.0001)"),
            ("adv_abs_mean", "round(avg(adv_abs_mean{}), 0.0001)"),
            ("train_frame_ratio", "round(avg(train_frame_ratio{}), 0.0001)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "Actor",
        "actor_throughput",
        [
            ("actor_predict_succ_cnt", "round(avg(actor_predict_succ_cnt{}), 0.01)"),
            ("actor_load_last_model_succ_cnt", "round(avg(actor_load_last_model_succ_cnt{}), 0.01)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "RwBase",
        "reward_base",
        [
            ("rw_total", "round(avg(rw_total{}), 0.01)"),
            ("rw_hp", "round(avg(rw_hp{}), 0.01)"),
            ("rw_tower", "round(avg(rw_tower{}), 0.01)"),
            ("rw_money", "round(avg(rw_money{}), 0.01)"),
            ("rw_exp", "round(avg(rw_exp{}), 0.01)"),
            ("rw_ep", "round(avg(rw_ep{}), 0.01)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "RwAtk",
        "reward_attack",
        [
            ("rw_kill", "round(avg(rw_kill{}), 0.01)"),
            ("rw_death", "round(avg(rw_death{}), 0.01)"),
            ("rw_last", "round(avg(rw_last{}), 0.01)"),
            ("rw_fwd", "round(avg(rw_fwd{}), 0.01)"),
            ("rw_lane", "round(avg(rw_lane{}), 0.01)"),
            ("rw_stuck", "round(avg(rw_stuck{}), 0.01)"),
            ("rw_home", "round(avg(rw_home{}), 0.01)"),
            ("rw_poke", "round(avg(rw_poke{}), 0.01)"),
            ("rw_first", "round(avg(rw_first{}), 0.01)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "RwEx",
        "reward_extra",
        [
            ("rw_msdmg", "round(avg(rw_msdmg{}), 0.01)"),
            ("rw_emhit", "round(avg(rw_emhit{}), 0.01)"),
            ("rw_ehero", "round(avg(rw_ehero{}), 0.01)"),
            ("rw_wave", "round(avg(rw_wave{}), 0.01)"),
            ("rw_ambush", "round(avg(rw_ambush{}), 0.01)"),
            ("rw_crab", "round(avg(rw_crab{}), 0.01)"),
        ],
    )
    config_dict = _add_line_panel(
        config_dict,
        "Env",
        "env_stats",
        [
            ("self_tower_hp", "round(avg(self_tower_hp{}), 0.01)"),
            ("enemy_tower_hp", "round(avg(enemy_tower_hp{}), 0.01)"),
            ("money_per_frame", "round(avg(money_per_frame{}), 0.01)"),
            ("hurt_by_hero", "round(avg(hurt_by_hero{}), 0.01)"),
            ("hurt_to_hero", "round(avg(hurt_to_hero{}), 0.01)"),
            ("kill", "round(avg(kill{}), 0.01)"),
            ("death", "round(avg(death{}), 0.01)"),
        ],
    )

    return config_dict.end_group().build()
