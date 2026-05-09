#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Collect buff/mark observations from live frames and dump a compact catalog.
"""

import json
import os


def _get(mapping, *keys, default=None):
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            return mapping[key]
    return default


class BuffTracker:
    def __init__(self, logger=None):
        self.logger = logger
        self.frames_seen = 0
        self.heroes = {}
        self.generic_buff_skills = set()
        self.generic_buff_marks = {}

    def observe_frame_state(self, frame_state, frame_no=None):
        if not frame_state:
            return
        self.frames_seen += 1
        frame_no = frame_no if frame_no is not None else _get(frame_state, "frame_no", "frameNo", default=None)
        for hero in frame_state.get("hero_states", []):
            self._observe_hero(hero, frame_no)
        for npc in frame_state.get("npc_states", []):
            self._observe_actor_buffs(npc)

    def _observe_actor_buffs(self, actor_state):
        buff_state = actor_state.get("buff_state", {})
        for buff_skill in buff_state.get("buff_skills", []):
            buff_id = _get(buff_skill, "configId", "config_id", default=0)
            if buff_id:
                self.generic_buff_skills.add(buff_id)
        for buff_mark in buff_state.get("buff_marks", []):
            mark_id = _get(buff_mark, "configId", "config_id", default=0)
            layer = _get(buff_mark, "layer", default=0)
            if mark_id:
                self.generic_buff_marks[mark_id] = max(self.generic_buff_marks.get(mark_id, 0), layer)

    def _observe_hero(self, hero_state, frame_no):
        hero_id = _get(hero_state, "config_id", "configId", default=0)
        hero_entry = self.heroes.setdefault(
            str(hero_id),
            {
                "hero_id": hero_id,
                "skill_buffs": set(),
                "mark_max_layers": {},
                "passive_skill_ids": set(),
                "sample_frames": [],
            },
        )

        buff_state = hero_state.get("buff_state", {})
        buff_skills = buff_state.get("buff_skills", [])
        buff_marks = buff_state.get("buff_marks", [])

        current_skill_ids = []
        current_mark_ids = []

        for buff_skill in buff_skills:
            buff_id = _get(buff_skill, "configId", "config_id", default=0)
            if buff_id:
                hero_entry["skill_buffs"].add(buff_id)
                self.generic_buff_skills.add(buff_id)
                current_skill_ids.append(buff_id)

        for buff_mark in buff_marks:
            mark_id = _get(buff_mark, "configId", "config_id", default=0)
            layer = _get(buff_mark, "layer", default=0)
            if mark_id:
                hero_entry["mark_max_layers"][mark_id] = max(hero_entry["mark_max_layers"].get(mark_id, 0), layer)
                self.generic_buff_marks[mark_id] = max(self.generic_buff_marks.get(mark_id, 0), layer)
                current_mark_ids.append((mark_id, layer))

        for passive in hero_state.get("passive_skill", []):
            passive_id = _get(passive, "passive_skillid", "passiveSkillId", default=0)
            if passive_id:
                hero_entry["passive_skill_ids"].add(passive_id)

        if (current_skill_ids or current_mark_ids) and len(hero_entry["sample_frames"]) < 8:
            hero_entry["sample_frames"].append(
                {
                    "frame_no": frame_no,
                    "skill_buffs": sorted(current_skill_ids),
                    "marks": [{"id": mark_id, "layer": layer} for mark_id, layer in current_mark_ids],
                }
            )

    def dump(self, output_path):
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        payload = {
            "frames_seen": self.frames_seen,
            "all_skill_buffs": sorted(self.generic_buff_skills),
            "all_mark_max_layers": {str(key): value for key, value in sorted(self.generic_buff_marks.items())},
            "heroes": {},
        }
        for hero_id, hero_entry in sorted(self.heroes.items(), key=lambda item: int(item[0])):
            payload["heroes"][hero_id] = {
                "hero_id": hero_entry["hero_id"],
                "skill_buffs": sorted(hero_entry["skill_buffs"]),
                "mark_max_layers": {str(key): value for key, value in sorted(hero_entry["mark_max_layers"].items())},
                "passive_skill_ids": sorted(hero_entry["passive_skill_ids"]),
                "sample_frames": hero_entry["sample_frames"],
            }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

        if self.logger:
            self.logger.info(f"buff tracker dumped to {output_path}")
        return payload
