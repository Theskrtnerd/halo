"""Structural interface for native-tool pilot suites."""

from typing import Protocol


class PilotEpisode(Protocol):
    events: list

    def messages(self, arm: str) -> list: ...
    def tools(self) -> list: ...
    def call(self, name: str, args: dict): ...
    def grade(self, events: list, final: str) -> dict: ...


class PilotItem(Protocol):
    id: str
    seed: int
    split: str
    family: str

    def episode(self, condition: str) -> PilotEpisode: ...
    def metadata(self) -> dict: ...
