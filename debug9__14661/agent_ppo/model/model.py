#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Actor-critic PPO network aligned with the "others" modular encoder.

The external sample interface still names the recurrent states as LSTM states.
Internally this model uses GRU as requested: the hidden state is the GRU state,
and the cell state is returned unchanged as a compatibility placeholder.
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import ModuleDict

from agent_ppo.conf.conf import Args, Config, DimConfig


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_name = Config.NETWORK_NAME
        self.data_split_shape = Config.DATA_SPLIT_SHAPE
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.lstm_unit_size = Config.LSTM_UNIT_SIZE
        self.dim_public = Config.DIM_PUBLIC
        self.seri_vec_split_shape = Config.SERI_VEC_SPLIT_SHAPE
        self.m_learning_rate = Config.INIT_LEARNING_RATE_START
        self.m_var_beta = Config.BETA_START
        self.log_epsilon = Config.LOG_EPSILON
        self.label_size_list = Config.LABEL_SIZE_LIST
        self.is_reinforce_task_list = Config.IS_REINFORCE_TASK_LIST
        self.min_policy = Config.MIN_POLICY
        self.clip_param = Config.CLIP_PARAM
        self.restore_list = []
        self.var_beta = self.m_var_beta
        self.learning_rate = self.m_learning_rate
        self.target_embed_dim = Config.TARGET_EMBED_DIM
        self.cut_points = [value[0] for value in Config.data_shapes]
        self.legal_action_size = Config.LEGAL_ACTION_SIZE_LIST

        self.feature_dim = Config.SERI_VEC_SPLIT_SHAPE[0][0]
        self.legal_action_dim = int(np.sum(Config.LEGAL_ACTION_SIZE_LIST))
        self.lstm_hidden_dim = Config.LSTM_UNIT_SIZE

        self.single_hero_feature_dim = int(DimConfig.DIM_OF_HERO_EMY[0])
        self.single_soldier_feature_dim = int(DimConfig.DIM_OF_SOLDIER_1_4[0])
        self.single_organ_feature_dim = int(DimConfig.DIM_OF_ORGAN_1[0])
        self.single_river_crab_feature_dim = int(DimConfig.DIM_OF_RIVER_CRAB[0])
        self.single_bullet_feature_dim = int(DimConfig.DIM_OF_BULLET_1_9[0])

        self.all_hero_feature_dim = int(np.sum(DimConfig.DIM_OF_HERO_FRD)) + int(
            np.sum(DimConfig.DIM_OF_HERO_EMY)
        )
        self.all_soldier_feature_dim = int(np.sum(DimConfig.DIM_OF_SOLDIER_1_4)) + int(
            np.sum(DimConfig.DIM_OF_SOLDIER_5_8)
        )
        self.all_organ_feature_dim = int(np.sum(DimConfig.DIM_OF_ORGAN_1)) + int(
            np.sum(DimConfig.DIM_OF_ORGAN_2)
        )
        self.all_bullet_feature_dim = int(np.sum(DimConfig.DIM_OF_BULLET_1_9)) + int(
            np.sum(DimConfig.DIM_OF_BULLET_10)
        )

        self.position_mlp = MLP([Args.DIM_DISTANCE, 128, 64], "position_mlp")
        self.position_delta_dim = 64 - Args.DIM_DISTANCE
        self.unit_no_pos_mlp = MLP([Args.DIM_UNIT - Args.DIM_DISTANCE, 64, 32], "unit_no_pos_mlp")
        self.unit_delta_dim = 64 + 32 - Args.DIM_UNIT

        fc_hero_dim_list = [self.single_hero_feature_dim + self.unit_delta_dim, 512, 256, 128]
        self.hero_mlp = MLP(fc_hero_dim_list[:-1], "hero_mlp", non_linearity_last=True)
        self.hero_frd_fc = make_fc_layer(fc_hero_dim_list[-2], fc_hero_dim_list[-1])
        self.hero_emy_fc = make_fc_layer(fc_hero_dim_list[-2], fc_hero_dim_list[-1])

        fc_soldier_dim_list = [self.single_soldier_feature_dim + self.unit_delta_dim, 128, 64, 32]
        self.soldier_mlp = MLP(fc_soldier_dim_list[:-1], "soldier_mlp", non_linearity_last=True)
        self.soldier_frd_fc = make_fc_layer(fc_soldier_dim_list[-2], fc_soldier_dim_list[-1])
        self.soldier_emy_fc = make_fc_layer(fc_soldier_dim_list[-2], fc_soldier_dim_list[-1])

        fc_river_crab_list = [self.single_river_crab_feature_dim + self.unit_delta_dim, 128, 64, 32]
        self.river_crab_mlp = MLP(fc_river_crab_list, "river_crab_mlp")

        fc_organ_dim_list = [self.single_organ_feature_dim + self.unit_delta_dim, 128, 64, 32]
        self.organ_mlp = MLP(fc_organ_dim_list[:-1], "organ_mlp", non_linearity_last=True)
        self.organ_frd_fc = make_fc_layer(fc_organ_dim_list[-2], fc_organ_dim_list[-1])
        self.organ_emy_fc = make_fc_layer(fc_organ_dim_list[-2], fc_organ_dim_list[-1])

        fc_bullet_list = [self.single_bullet_feature_dim + self.position_delta_dim, 64, 64, 32]
        self.bullet_mlp = MLP(fc_bullet_list[:-1], "bullet_mlp", non_linearity_last=True)
        self.bullet_hero_fc = make_fc_layer(fc_bullet_list[-2], fc_bullet_list[-1])
        self.bullet_organ_fc = make_fc_layer(fc_bullet_list[-2], fc_bullet_list[-1])

        concat_dim = (
            fc_hero_dim_list[-1] * 2
            + fc_soldier_dim_list[-1] * 2
            + fc_river_crab_list[-1]
            + fc_organ_dim_list[-1] * 2
            + fc_bullet_list[-1] * 2
        )
        self.concat_mlp = MLP([concat_dim, self.lstm_unit_size], "concat_mlp", non_linearity_last=True)
        self.concate_mlp_other = MLP([concat_dim, 512, self.lstm_unit_size], "concat_other_mlp")
        self.lstm_and_linear_mlp = MLP(
            [self.lstm_unit_size * 2, self.dim_public],
            "lstm_and_linear_mlp",
            non_linearity_last=True,
        )

        self.gru = nn.GRU(
            input_size=self.lstm_unit_size,
            hidden_size=self.lstm_unit_size,
            num_layers=1,
            bias=True,
            batch_first=True,
            dropout=Config.GRU_DROPOUT,
            bidirectional=False,
        )

        self.label_mlp = ModuleDict(
            {
                f"hero_label{label_index}_mlp": MLP(
                    [self.dim_public, self.label_size_list[label_index]],
                    f"hero_label{label_index}_mlp",
                )
                for label_index in range(len(self.label_size_list) - 1)
            }
        )

        self.lstm_tar_embed_mlp = make_fc_layer(self.dim_public, self.target_embed_dim)
        self.target_key_mlp = make_fc_layer(32, self.target_embed_dim, use_bias=False)
        self.target_value_mlp = make_fc_layer(32, self.target_embed_dim, use_bias=False)
        self.target_score_mlp = make_fc_layer(self.target_embed_dim, 1)
        self.value_mlp = MLP([self.dim_public, 64, 1], "hero_value_mlp")

    def process_sub_feature(self, x, mlp, is_unit: bool):
        ret = [x]
        dim_suffix = Args.DIM_DISTANCE
        if is_unit:
            unit_no_pos = self.unit_no_pos_mlp(x[..., -Args.DIM_UNIT : -Args.DIM_DISTANCE])
            ret.append(unit_no_pos)
            dim_suffix = Args.DIM_UNIT
        pos = self.position_mlp(x[..., -Args.DIM_DISTANCE :])
        ret.append(pos)
        ret[0] = x[..., :-dim_suffix]
        return mlp(torch.cat(ret, dim=-1))

    def forward(self, data_list, inference=False):
        feature_vec, lstm_hidden_init, lstm_cell_init = data_list

        (
            hero_tensor,
            soldier_tensor,
            river_crab_tensor,
            organ_tensor,
            bullet_tensor,
        ) = feature_vec.split(
            [
                self.all_hero_feature_dim,
                self.all_soldier_feature_dim,
                self.single_river_crab_feature_dim,
                self.all_organ_feature_dim,
                self.all_bullet_feature_dim,
            ],
            dim=1,
        )
        hero_vec_list = hero_tensor.split(
            [int(np.sum(DimConfig.DIM_OF_HERO_FRD)), int(np.sum(DimConfig.DIM_OF_HERO_EMY))],
            dim=1,
        )
        soldier_vec_list = soldier_tensor.split(
            [int(np.sum(DimConfig.DIM_OF_SOLDIER_1_4)), int(np.sum(DimConfig.DIM_OF_SOLDIER_5_8))],
            dim=1,
        )
        organ_vec_list = organ_tensor.split(
            [int(np.sum(DimConfig.DIM_OF_ORGAN_1)), int(np.sum(DimConfig.DIM_OF_ORGAN_2))],
            dim=1,
        )
        bullet_vec_list = bullet_tensor.split(
            [int(np.sum(DimConfig.DIM_OF_BULLET_1_9)), int(np.sum(DimConfig.DIM_OF_BULLET_10))],
            dim=1,
        )

        hero_frd_parts = hero_vec_list[0].split(DimConfig.DIM_OF_HERO_FRD, dim=1)
        hero_emy_parts = hero_vec_list[1].split(DimConfig.DIM_OF_HERO_EMY, dim=1)
        soldier_frd_parts = soldier_vec_list[0].split(DimConfig.DIM_OF_SOLDIER_1_4, dim=1)
        soldier_emy_parts = soldier_vec_list[1].split(DimConfig.DIM_OF_SOLDIER_5_8, dim=1)
        organ_frd_parts = organ_vec_list[0].split(DimConfig.DIM_OF_ORGAN_1, dim=1)
        organ_emy_parts = organ_vec_list[1].split(DimConfig.DIM_OF_ORGAN_2, dim=1)
        bullet_hero_parts = bullet_vec_list[0].split(DimConfig.DIM_OF_BULLET_1_9, dim=1)
        bullet_organ_parts = bullet_vec_list[1].split(DimConfig.DIM_OF_BULLET_10, dim=1)

        tar_embed_list = []

        hero_emy_result_list = []
        for hero_emy in hero_emy_parts:
            out = self.hero_emy_fc(self.process_sub_feature(hero_emy, self.hero_mlp, True))
            _, tar_embed = out.split([96, 32], dim=1)
            tar_embed_list.append(tar_embed)
            hero_emy_result_list.append(out)
        hero_emy_concat_result = torch.cat(hero_emy_result_list, dim=1)

        hero_frd_result_list = []
        for hero_frd in hero_frd_parts:
            out = self.hero_frd_fc(self.process_sub_feature(hero_frd, self.hero_mlp, True))
            _, tar_embed = out.split([96, 32], dim=1)
            tar_embed_list.append(tar_embed)
            hero_frd_result_list.append(out)
        hero_frd_concat_result = torch.cat(hero_frd_result_list, dim=1)

        soldier_frd_result_list = []
        for soldier_frd in soldier_frd_parts:
            out = self.soldier_frd_fc(self.process_sub_feature(soldier_frd, self.soldier_mlp, True))
            soldier_frd_result_list.append(out)
        soldier_frd_concat_result = torch.cat(soldier_frd_result_list, dim=1).reshape(-1, 4, 32).max(dim=1).values

        soldier_emy_result_list = []
        for soldier_emy in soldier_emy_parts:
            out = self.soldier_emy_fc(self.process_sub_feature(soldier_emy, self.soldier_mlp, True))
            soldier_emy_result_list.append(out)
            tar_embed_list.append(out)
        soldier_emy_concat_result = torch.cat(soldier_emy_result_list, dim=1).reshape(-1, 4, 32).max(dim=1).values

        river_crab_result = self.process_sub_feature(river_crab_tensor, self.river_crab_mlp, True)

        organ_frd_result_list = []
        for organ_frd in organ_frd_parts:
            out = self.organ_frd_fc(self.process_sub_feature(organ_frd, self.organ_mlp, True))
            organ_frd_result_list.append(out)
        organ_frd_concat_result = torch.cat(organ_frd_result_list, dim=1)

        organ_emy_result_list = []
        for organ_emy in organ_emy_parts:
            out = self.organ_emy_fc(self.process_sub_feature(organ_emy, self.organ_mlp, True))
            organ_emy_result_list.append(out)
            tar_embed_list.append(out)
        organ_emy_concat_result = torch.cat(organ_emy_result_list, dim=1)

        bullet_hero_result_list = []
        for bullet_hero in bullet_hero_parts:
            out = self.bullet_hero_fc(self.process_sub_feature(bullet_hero, self.bullet_mlp, False))
            bullet_hero_result_list.append(out)
        bullet_hero_concat_result = torch.cat(bullet_hero_result_list, dim=1).reshape(-1, 9, 32).max(dim=1).values

        bullet_organ_result_list = []
        for bullet_organ in bullet_organ_parts:
            out = self.bullet_organ_fc(self.process_sub_feature(bullet_organ, self.bullet_mlp, False))
            bullet_organ_result_list.append(out)
        bullet_organ_concat_result = torch.cat(bullet_organ_result_list, dim=1)

        no_target_embed = 0.1 * torch.ones_like(tar_embed_list[-1], device=feature_vec.device)
        tar_embed_list.insert(0, no_target_embed)
        tar_embed_list.append(0.1 * torch.ones_like(tar_embed_list[-1], device=feature_vec.device))
        tar_embedding = torch.stack(tar_embed_list, dim=1)

        concat_result = torch.cat(
            [
                hero_frd_concat_result,
                hero_emy_concat_result,
                soldier_frd_concat_result,
                soldier_emy_concat_result,
                river_crab_result,
                organ_frd_concat_result,
                organ_emy_concat_result,
                bullet_hero_concat_result,
                bullet_organ_concat_result,
            ],
            dim=1,
        )

        recurrent_input = self.concat_mlp(concat_result).reshape(
            -1, self.lstm_time_steps, self.lstm_unit_size
        )
        gru_outputs, hidden_state = self.gru(recurrent_input, lstm_hidden_init.unsqueeze(0))
        gru_outputs = gru_outputs.reshape(-1, self.lstm_unit_size)

        public_mlp_result = self.concate_mlp_other(concat_result)
        public_result = self.lstm_and_linear_mlp(torch.cat([gru_outputs, public_mlp_result], dim=-1))

        result_list = [
            self.label_mlp[f"hero_label{label_index}_mlp"](public_result)
            for label_index in range(len(self.label_size_list) - 1)
        ]
        result_list.append(self.target_attention(public_result, tar_embedding))
        result_list.append(self.value_mlp(public_result))

        logits = torch.flatten(torch.cat(result_list[:-1], 1), start_dim=1)
        value = result_list[-1]

        if inference:
            return [logits, value, lstm_cell_init.unsqueeze(0), hidden_state]
        return result_list

    def target_attention(self, public_result, tar_embedding):
        query = self.lstm_tar_embed_mlp(public_result).unsqueeze(1)
        key = self.target_key_mlp(tar_embedding)
        value = self.target_value_mlp(tar_embedding)

        attention_logits = torch.sum(query * key, dim=-1) / np.sqrt(self.target_embed_dim)
        attention_weights = F.softmax(attention_logits, dim=-1).unsqueeze(-1)
        target_context = attention_weights * value
        target_hidden = torch.tanh(query + key + target_context)
        target_bias = self.target_score_mlp(target_hidden).squeeze(-1)
        target_logits = attention_logits + target_bias

        hero_target_index = Config.ENEMY_HERO_TARGET_INDEX
        hero_target_bias = Config.ENEMY_HERO_TARGET_LOGIT_BIAS
        if hero_target_bias != 0 and 0 <= hero_target_index < target_logits.shape[1]:
            preference = torch.zeros_like(target_logits)
            preference[:, hero_target_index] = hero_target_bias
            target_logits = target_logits + preference
        return target_logits

    def compute_loss(self, data_list, rst_list):
        seri_vec = data_list[0].reshape(-1, self.data_split_shape[0])
        reward = data_list[1].reshape(-1, self.data_split_shape[1]).squeeze(dim=1)
        advantage = data_list[2].reshape(-1, self.data_split_shape[2]).squeeze(dim=1)
        frame_is_train = data_list[-3].reshape(-1, self.data_split_shape[-3]).squeeze(dim=1)

        label_list = [
            data_list[4 + i].reshape(-1, self.data_split_shape[4 + i]).long().squeeze(dim=1)
            for i in range(len(self.label_size_list))
        ]
        old_label_probability_list = [
            data_list[4 + len(self.label_size_list) + i]
            .reshape(-1, self.data_split_shape[4 + len(self.label_size_list) + i])
            for i in range(len(self.label_size_list))
        ]
        weight_list = [
            data_list[4 + 2 * len(self.label_size_list) + i]
            .reshape(-1, self.data_split_shape[4 + 2 * len(self.label_size_list) + i])
            .squeeze(dim=1)
            for i in range(len(self.label_size_list))
        ]

        label_result = rst_list[:-1]
        value_result = rst_list[-1].squeeze(dim=1)

        _, split_feature_legal_action = torch.split(
            seri_vec,
            [np.prod(self.seri_vec_split_shape[0]), np.prod(self.seri_vec_split_shape[1])],
            dim=1,
        )
        feature_legal_action_shape = list(self.seri_vec_split_shape[1])
        feature_legal_action_shape.insert(0, -1)
        feature_legal_action = split_feature_legal_action.reshape(feature_legal_action_shape)
        legal_action_flag_list = torch.split(feature_legal_action, self.label_size_list, dim=1)

        self.value_cost = 0.5 * torch.mean(torch.square(reward - value_result), dim=0)

        epsilon = 1e-5
        boundary = torch.tensor(1e20, device=value_result.device)
        self.policy_cost = torch.tensor(0.0, device=value_result.device)
        label_probability_list = []

        for task_index, is_reinforce in enumerate(self.is_reinforce_task_list):
            if not is_reinforce:
                continue
            one_hot_actions = nn.functional.one_hot(label_list[task_index], self.label_size_list[task_index])
            legal_mask = (1 - legal_action_flag_list[task_index]) * boundary
            logits_subtract_max = torch.clamp(
                label_result[task_index]
                - torch.max(label_result[task_index] - legal_mask, dim=1, keepdim=True).values,
                -boundary,
                1,
            )
            exp_logits = legal_action_flag_list[task_index] * torch.exp(logits_subtract_max) + self.min_policy
            label_probability = exp_logits / exp_logits.sum(1, keepdim=True)
            label_probability_list.append(label_probability)

            policy_p = (one_hot_actions * label_probability).sum(1)
            policy_log_p = torch.log(policy_p + epsilon)
            old_policy_p = (one_hot_actions * old_label_probability_list[task_index] + epsilon).sum(1)
            old_policy_log_p = torch.log(old_policy_p)
            ratio = torch.exp(policy_log_p - old_policy_log_p)
            clip_ratio = ratio.clamp(0.0, 3.0)

            surr1 = clip_ratio * advantage
            surr2 = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param) * advantage
            train_weight = weight_list[task_index].float() * frame_is_train
            temp_policy_loss = -torch.sum(torch.minimum(surr1, surr2) * train_weight) / torch.maximum(
                torch.sum(train_weight), torch.tensor(1.0, device=value_result.device)
            )
            self.policy_cost = self.policy_cost + temp_policy_loss

        entropy_loss_list = []
        current_entropy_loss_index = 0
        for task_index, is_reinforce in enumerate(self.is_reinforce_task_list):
            if is_reinforce:
                temp_entropy_loss = -torch.sum(
                    label_probability_list[current_entropy_loss_index]
                    * legal_action_flag_list[task_index]
                    * torch.log(label_probability_list[current_entropy_loss_index] + epsilon),
                    dim=1,
                )
                train_weight = weight_list[task_index].float() * frame_is_train
                temp_entropy_loss = -torch.sum(temp_entropy_loss * train_weight) / torch.maximum(
                    torch.sum(train_weight), torch.tensor(1.0, device=value_result.device)
                )
                entropy_loss_list.append(temp_entropy_loss)
                current_entropy_loss_index += 1
            else:
                entropy_loss_list.append(torch.tensor(0.0, device=value_result.device))

        self.entropy_cost = torch.stack(entropy_loss_list).sum()
        self.entropy_cost_list = entropy_loss_list
        self.loss = self.value_cost + self.policy_cost + self.var_beta * self.entropy_cost

        return self.loss, [
            self.loss,
            [self.value_cost, self.policy_cost, self.entropy_cost],
        ]

    def set_train_mode(self):
        self.lstm_time_steps = Config.LSTM_TIME_STEPS
        self.train()

    def set_eval_mode(self):
        self.lstm_time_steps = 1
        self.eval()


def make_fc_layer(in_features: int, out_features: int, use_bias=True):
    fc_layer = nn.Linear(in_features, out_features, bias=use_bias)
    nn.init.orthogonal_(fc_layer.weight)
    if use_bias:
        nn.init.zeros_(fc_layer.bias)
    return fc_layer


class MLP(nn.Module):
    def __init__(
        self,
        fc_feat_dim_list: List[int],
        name: str,
        non_linearity: nn.Module = nn.ReLU,
        non_linearity_last: bool = False,
    ):
        super().__init__()
        self.fc_layers = nn.Sequential()
        for i in range(len(fc_feat_dim_list) - 1):
            self.fc_layers.add_module(f"{name}_fc{i + 1}", make_fc_layer(fc_feat_dim_list[i], fc_feat_dim_list[i + 1]))
            if i + 1 < len(fc_feat_dim_list) - 1 or non_linearity_last:
                self.fc_layers.add_module(f"{name}_non_linear{i + 1}", non_linearity())

    def forward(self, data):
        return self.fc_layers(data)
