"""HTML dashboard rendering for Wumpus episodes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from html import escape
from typing import Sequence

from .config import EnvironmentConfig
from .environment import Coords, Orientation
from .history import EpisodeStats, StepSnapshot


@dataclass
class HtmlReportWriter:
    config: EnvironmentConfig
    reveal: bool
    output_dir: Path

    def write(self, episode_index: int, history: list[StepSnapshot]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = self.output_dir / f"episode-{episode_index:03d}-{timestamp}.html"
        filename.write_text(self._render_document(episode_index, timestamp, history), encoding="utf-8")
        return filename

    def write_aggregate_report(
        self,
        aggregate_metrics: dict[str, float | int],
        per_episode_rows: Sequence[tuple[int, EpisodeStats]],
    ) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = self.output_dir / f"aggregate-{timestamp}.html"
        filename.write_text(
            self._render_aggregate_document(timestamp, aggregate_metrics, per_episode_rows),
            encoding="utf-8",
        )
        return filename


    def _render_document(self, episode_index: int, timestamp: str, history: list[StepSnapshot]) -> str:
        steps_html = "\n".join(self._render_step_card(snapshot) for snapshot in history)
        summary = self._episode_summary(history)
        css = _CSS_STYLES
        title = f"Wumpus Episode {episode_index}"
        return f"""
<!DOCTYPE html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <title>{escape(title)}</title>
    <style>{css}</style>
  </head>
  <body>
    <header>
      <h1>{escape(title)}</h1>
      <p>Generated {escape(timestamp)} · Grid {self.config.width}x{self.config.height}</p>
      <div class=\"summary\">{summary}</div>
    </header>
    <main>
      {steps_html}
    </main>
  </body>
</html>
"""

    def _render_aggregate_document(
        self,
        timestamp: str,
        aggregate: dict[str, float | int],
        per_episode_rows: Sequence[tuple[int, EpisodeStats]],
    ) -> str:
        summary_cards = self._render_aggregate_cards(aggregate)
        episode_table = self._render_episode_table(per_episode_rows)
        css = _CSS_STYLES
        title = "Wumpus Aggregate Summary"
        return f"""
<!DOCTYPE html>
<html lang=\"en\">
  <head>
    <meta charset=\"utf-8\" />
    <title>{escape(title)}</title>
    <style>{css}</style>
  </head>
  <body>
    <header>
      <h1>{escape(title)}</h1>
      <p>Generated {escape(timestamp)} · Grid {self.config.width}x{self.config.height}</p>
    </header>
    <main>
      <section>
        <h2>Aggregate Metrics</h2>
        <div class=\"aggregate-grid\">{summary_cards}</div>
      </section>
      <section>
        <h2>Episodes</h2>
        {episode_table}
      </section>
    </main>
  </body>
</html>
"""

    def _episode_summary(self, history: list[StepSnapshot]) -> str:
        total_reward = sum(snapshot.percept.reward for snapshot in history)
        terminals = [snap for snap in history if snap.percept.terminated]
        terminal_text = "terminated" if terminals else "incomplete"
        return (
            f"Total reward: {total_reward:+.0f} · Steps: {len(history) - 1} · "
            f"Status: {terminal_text}"
        )

    def _render_step_card(self, snapshot: StepSnapshot) -> str:
        percept_tags = "".join(
            self._render_tag(name, getattr(snapshot.percept, name))
            for name in ("stench", "breeze", "glitter", "bump", "scream")
        )
        metadata = (
            f"<div class=\"meta\">Reward Δ {snapshot.percept.reward:+.0f} · Terminated: {snapshot.percept.terminated}</div>"
        )
        board_html = self._render_board(snapshot)
        return (
            f"<section class=\"step-card\">"
            f"<div class=\"step-header\"><span>Step {snapshot.step}</span><span>{escape(snapshot.action)}</span></div>"
            f"{board_html}{metadata}<div class=\"tags\">{percept_tags}</div>"
            "</section>"
        )

    def _render_board(self, snapshot: StepSnapshot) -> str:
        env = snapshot.env
        agent_symbol = {
            Orientation.NORTH: "↑",
            Orientation.SOUTH: "↓",
            Orientation.EAST: "→",
            Orientation.WEST: "←",
        }[env.agent.orientation]
        cells = []
        for y in range(self.config.height - 1, -1, -1):
            for x in range(self.config.width):
                coords = Coords(x, y)
                classes: list[str] = ["cell"]
                symbol = "&nbsp;"
                coord_label = f"({coords.x + 1},{coords.y + 1})"
                if coords == env.agent.location:
                    symbol = agent_symbol
                    classes.append("agent")
                elif self.reveal:
                    if coords in env.pit_locations:
                        symbol = "P"
                        classes.append("pit")
                    elif env.gold_location == coords:
                        symbol = "G"
                        classes.append("gold")
                    elif env.wumpus_location == coords:
                        symbol = "W" if env.wumpus_alive else "w"
                        classes.append("wumpus" if env.wumpus_alive else "wumpus-dead")
                cells.append(
                    f"<div class=\"{' '.join(classes)}\" data-coord=\"{coord_label}\">"
                    f"<span class=\"coord-label\">{coord_label}</span>"
                    f"<span class=\"cell-symbol\">{symbol}</span>"
                    "</div>"
                )
        style = f"grid-template-columns: repeat({self.config.width}, 2.5rem);"
        return f"<div class=\"board\" style=\"{style}\">{''.join(cells)}</div>"

    def _render_tag(self, name: str, value: bool) -> str:
        state = "on" if value else "off"
        return f"<span class=\"tag {state}\">{name}:{value}</span>"

    def _render_aggregate_cards(self, aggregate: dict[str, float | int]) -> str:
        cards = [
            ("Episodes", f"{aggregate.get('episodes', 0)}"),
            ("Average Reward", f"{aggregate.get('average_reward', 0.0):+.2f}"),
            ("Total Reward", f"{aggregate.get('total_reward', 0.0):+.0f}"),
            (
                "Gold Grabbed",
                f"{aggregate.get('gold_grabbed', 0)}/{aggregate.get('episodes', 0)}",
            ),
            (
                "Escaped w/ Gold",
                f"{aggregate.get('escaped_with_gold', 0)}/{aggregate.get('episodes', 0)}",
            ),
            (
                "Avg Unique Cells",
                f"{aggregate.get('average_unique_cells', 0.0):.2f}",
            ),
        ]
        return "".join(
            f"<article class=\"aggregate-card\"><p class=\"label\">{escape(label)}</p><p class=\"value\">{escape(value)}</p></article>"
            for label, value in cards
        )

    def _render_episode_table(self, rows: Sequence[tuple[int, EpisodeStats]]) -> str:
        if not rows:
            return "<p>No episodes recorded.</p>"
        body_rows = "".join(
            "<tr>"
            f"<td>{episode}</td>"
            f"<td>{stats.reward:+.0f}</td>"
            f"<td>{'Yes' if stats.grabbed_gold else 'No'}</td>"
            f"<td>{'Yes' if stats.escaped_with_gold else 'No'}</td>"
            f"<td>{stats.unique_cells}</td>"
            "</tr>"
            for episode, stats in rows
        )
        return (
            "<table class=\"aggregate-table\">"
            "<thead><tr><th>Episode</th><th>Reward</th><th>Grabbed Gold</th><th>Escaped with Gold</th><th>Unique Cells</th></tr></thead>"
            f"<tbody>{body_rows}</tbody>"
            "</table>"
        )


_CSS_STYLES = r"""
body {
  font-family: "Segoe UI", system-ui, sans-serif;
  margin: 0;
  background: #f3f4f6;
  color: #111827;
}
header {
  background: #111827;
  color: #f9fafb;
  padding: 1.5rem;
}
main {
  padding: 1.5rem;
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
.step-card {
  background: #ffffff;
  border-radius: 0.75rem;
  padding: 1rem;
  box-shadow: 0 3px 8px rgba(15, 23, 42, 0.1);
}
.step-header {
  display: flex;
  justify-content: space-between;
  font-weight: 600;
  margin-bottom: 0.5rem;
}
.board {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(2.5rem, 1fr));
  gap: 0.2rem;
  margin-bottom: 0.5rem;
}
.cell {
  aspect-ratio: 1;
  border-radius: 0.4rem;
  border: 1px solid #e5e7eb;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.2rem;
  background: #f9fafb;
  position: relative;
  overflow: hidden;
}
.coord-label {
  position: absolute;
  left: 0.2rem;
  bottom: 0.2rem;
  font-size: 0.55rem;
  font-weight: 600;
  color: rgba(15, 23, 42, 0.45);
  pointer-events: none;
  z-index: 0;
}
.cell-symbol {
  position: relative;
  z-index: 1;
}
.cell.agent {
  background: #dbeafe;
  border-color: #93c5fd;
}
.cell.pit {
  background: #fee2e2;
  border-color: #fca5a5;
}
.cell.gold {
  background: #fef3c7;
  border-color: #fcd34d;
}
.cell.wumpus {
  background: #ffedd5;
  border-color: #fdba74;
}
.cell.wumpus-dead {
  background: #ede9fe;
  border-color: #c4b5fd;
}
.meta {
  font-size: 0.9rem;
  color: #4b5563;
  margin-bottom: 0.3rem;
}
.tags {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
}
.tag {
  padding: 0.2rem 0.5rem;
  border-radius: 999px;
  font-size: 0.8rem;
  border: 1px solid #d1d5db;
}
.tag.on {
  background: #dcfce7;
  border-color: #86efac;
}
.tag.off {
  background: #f3f4f6;
}
.aggregate-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(10rem, 1fr));
  gap: 1rem;
  margin: 1rem 0;
}
.aggregate-card {
  background: #ffffff;
  border-radius: 0.75rem;
  padding: 1rem;
  box-shadow: 0 3px 8px rgba(15, 23, 42, 0.1);
}
.aggregate-card .label {
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #6b7280;
  margin: 0;
}
.aggregate-card .value {
  font-size: 1.7rem;
  font-weight: 600;
  margin: 0.2rem 0 0;
}
.aggregate-table {
  width: 100%;
  border-collapse: collapse;
  background: #ffffff;
  border-radius: 0.75rem;
  overflow: hidden;
  box-shadow: 0 3px 8px rgba(15, 23, 42, 0.08);
}
.aggregate-table th,
.aggregate-table td {
  padding: 0.75rem 1rem;
  text-align: left;
}
.aggregate-table thead {
  background: #e5e7eb;
  text-transform: uppercase;
  font-size: 0.75rem;
  letter-spacing: 0.05em;
  color: #374151;
}
.aggregate-table tbody tr:nth-child(even) {
  background: #f9fafb;
}
"""
