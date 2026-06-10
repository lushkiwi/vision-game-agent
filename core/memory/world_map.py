"""Dead-reckoned per-room tile map (vision-pure spatial memory).

Positions are tile offsets from where the player stood when the current room
was entered; every displacement comes from the scroll estimator, every wall
from a blocked single-direction MOVE batch. The render is aligned with the
prompt's screen grid (player pinned at H5), so the model can read its own
movement history in the same coordinates it navigates by.

Known limit (documented, accepted): a step that lands ON a dialogue trigger
is not scroll-measured (the box corrupts the diff), so the map can drift one
tile in rare cases — it is advisory memory, never ground truth.
"""

from core.capture.base import COLUMN_LABELS, GRID_COLS, GRID_ROWS

PLAYER_SCREEN_COL = 7   # 0-indexed column H
PLAYER_SCREEN_ROW = 4   # 0-indexed row 5 → the prompt's "you are at H5/H6"


class WorldTracker:
    """Visited tiles, bumped walls, and a room counter for one session."""

    def __init__(self):
        self.room_no = 1
        self._reset_room()

    def _reset_room(self) -> None:
        self.x = 0
        self.y = 0
        self.visited: set[tuple[int, int]] = {(0, 0)}
        self.walls: set[tuple[int, int]] = set()
        self.examined: set[tuple[int, int]] = set()

    def advance(self, dx_tiles: int, dy_tiles: int) -> None:
        """Apply a measured displacement. Axis-aligned moves mark every tile
        along the path visited; mixed displacements mark the endpoint only
        (the path taken is unknown)."""
        if dx_tiles == 0 or dy_tiles == 0:
            step_x = (dx_tiles > 0) - (dx_tiles < 0)
            step_y = (dy_tiles > 0) - (dy_tiles < 0)
            for _ in range(abs(dx_tiles) + abs(dy_tiles)):
                self.x += step_x
                self.y += step_y
                self.visited.add((self.x, self.y))
        else:
            self.x += dx_tiles
            self.y += dy_tiles
            self.visited.add((self.x, self.y))

    def mark_wall(self, dx: int, dy: int) -> None:
        """Record the adjacent tile in direction (dx, dy) as impassable."""
        self.walls.add((self.x + dx, self.y + dy))

    def mark_examined(self, dx: int, dy: int) -> bool:
        """Record the faced tile as examined (a dialogue opened there).
        Returns True when it was ALREADY examined — the same text being
        re-read, which the loop calls out (session 14: 67 presses on one
        game console)."""
        tile = (self.x + dx, self.y + dy)
        repeated = tile in self.examined
        self.examined.add(tile)
        return repeated

    def mark_screen_walls(self, screen_cells: set[tuple[int, int]]) -> None:
        """Pre-mark screen-grid (col, row) cells as impassable — mechanically
        detected out-of-bounds void from the capture layer, so the map shows
        the room's black border as walls before the agent ever bumps it."""
        for col, row in screen_cells:
            self.walls.add((self.x + col - PLAYER_SCREEN_COL,
                            self.y + row - PLAYER_SCREEN_ROW))

    def enter_new_room(self) -> int:
        """Scene transition: archive nothing, start a fresh map. Returns the
        new room number (rooms are counted, not recognized)."""
        self.room_no += 1
        self._reset_room()
        return self.room_no

    def render_screen_map(self) -> str:
        """The visible 15x10 window of this room's discovered tiles, aligned
        with the prompt grid: P = player (H5), o = already examined,
        # = blocked (bumped wall or void), . = walked, ? = never visited."""
        lines = ["   " + COLUMN_LABELS]
        for row in range(GRID_ROWS):
            cells = []
            for col in range(GRID_COLS):
                world_x = self.x + col - PLAYER_SCREEN_COL
                world_y = self.y + row - PLAYER_SCREEN_ROW
                if (col, row) == (PLAYER_SCREEN_COL, PLAYER_SCREEN_ROW):
                    cells.append("P")
                elif (world_x, world_y) in self.examined:
                    cells.append("o")
                elif (world_x, world_y) in self.walls:
                    cells.append("#")
                elif (world_x, world_y) in self.visited:
                    cells.append(".")
                else:
                    cells.append("?")
            lines.append(f"{row + 1:>2} " + "".join(cells))
        return "\n".join(lines)
