"""
parser.py

Loads TarMAC communication logs saved by EpisodeRunner.

Author: TarMAC Analysis Toolkit
"""

from pathlib import Path
import pickle


class CommunicationLog:
    """
    Wrapper around a single episode communication log.
    """

    def __init__(self, data):

        self.data = data

    def __len__(self):
        return len(self.data)

    def timesteps(self):
        return [entry["timestep"] for entry in self.data]

    def get_timestep(self, timestep):

        for entry in self.data:
            if entry["timestep"] == timestep:
                return entry

        raise ValueError(f"Timestep {timestep} not found.")

    def get_round(self, timestep, round_id=0):

        step = self.get_timestep(timestep)

        return step["communication"][round_id]

    def get_attention(self, timestep, round_id=0):

        return self.get_round(
            timestep,
            round_id
        )["attention"].squeeze(0)

    def get_scores(self, timestep, round_id=0):

        return self.get_round(
            timestep,
            round_id
        )["scores"].squeeze(0)

    def get_queries(self, timestep, round_id=0):

        return self.get_round(
            timestep,
            round_id
        )["query"].squeeze(0)

    def get_keys(self, timestep, round_id=0):

        return self.get_round(
            timestep,
            round_id
        )["key"].squeeze(0)

    def get_values(self, timestep, round_id=0):

        return self.get_round(
            timestep,
            round_id
        )["value"].squeeze(0)

    def get_received(self, timestep, round_id=0):

        return self.get_round(
            timestep,
            round_id
        )["received"].squeeze(0)


def load_episode(path):

    path = Path(path)

    with open(path, "rb") as f:

        data = pickle.load(f)

    return CommunicationLog(data)


def load_directory(path):

    path = Path(path)

    episodes = []

    for file in sorted(path.glob("*.pkl")):

        episodes.append(load_episode(file))

    return episodes