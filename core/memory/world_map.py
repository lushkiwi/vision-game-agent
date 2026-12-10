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

from core.capture.base import COLUMN_LABELS, GRID_COLS, GRID_ROWS, TILE_PX

PLAYER_SCREEN_COL = 7   # 0-indexed column H
PLAYER_SCREEN_ROW = 4   # 0-indexed row 5 → the prompt's "you are at H5/H6"

# Room re-identification (session 18: the same two rooms were allocated
# numbers 2-30 across 29 stair transits, wiping MAP MEMORY each time).
# A room's fingerprint is its entry frame's per-cell mean luma. Re-entering
# through the same door reproduces the same camera position, so re-entry
# frames are near-identical: measured on the session-18 corpus, same-door
# re-entries differ by ≤0.1 mean luma per cell, different rooms by ≥4.8.
# The threshold guards the dangerous direction — merging two DIFFERENT
# rooms corrupts the map; a missed match merely costs a fresh number.
ROOM_MATCH_MAX_DIFF = 2.0


def _cell_luma_vector(viewport) -> list[float]:
    """Per-tile-cell mean luma over the 15x10 screen grid (240x160 frame)."""
    gray = viewport.convert("L")
    vector = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            cell = gray.crop((col * TILE_PX, row * TILE_PX,
                              (col + 1) * TILE_PX, (row + 1) * TILE_PX))
            histogram = cell.histogram()
            vector.append(sum(luma * count for luma, count
                              in enumerate(histogram)) / (TILE_PX * TILE_PX))
    return vector


class WorldTracker:
    """Visited tiles, bumped walls, and a room counter for one session."""

    def __init__(self):
        self.room_no = 1
        self.last_entry_was_revisit = False
        self._rooms: dict[int, dict] = {}    # archived per-room state
        self._next_room_no = 2
        self._fingerprint: list[float] | None = None
        self._fp_pos = (0, 0)                # player tile when fingerprinted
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

    def seed_fingerprint(self, viewport) -> None:
        """Fingerprint the CURRENT room from this frame — used once at
        session start (rooms entered later are fingerprinted by
        enter_new_room). No-op when the room already has one."""
        if self._fingerprint is None:
            self._fingerprint = _cell_luma_vector(viewport)
            self._fp_pos = (self.x, self.y)

    def enter_new_room(self, viewport=None) -> int:
        """Scene transition: archive the room being left, then either
        RECOGNIZE the destination (same-door re-entry: its entry frame
        matches an archived fingerprint → that room's map resumes, the
        player standing on its entry tile) or start a fresh map under a
        never-reused number. A room re-entered through a DIFFERENT door
        gets a separate number — its entry frame is a different camera
        position (documented, accepted: bounded by door count, not by
        transit count)."""
        self._rooms[self.room_no] = {
            "fingerprint": self._fingerprint, "fp_pos": self._fp_pos,
            "visited": self.visited, "walls": self.walls,
            "examined": self.examined,
        }
        matched = self._match_room(viewport)
        if matched is not None:
            state = self._rooms[matched]
            self.room_no = matched
            self.last_entry_was_revisit = True
            self._fingerprint = state["fingerprint"]
            self._fp_pos = state["fp_pos"]
            self.x, self.y = state["fp_pos"]
            self.visited = state["visited"]
            self.visited.add((self.x, self.y))
            self.walls = state["walls"]
            self.examined = state["examined"]
            return self.room_no
        self.room_no = self._next_room_no
        self._next_room_no += 1
        self.last_entry_was_revisit = False
        self._reset_room()
        self._fingerprint = (None if viewport is None
                             else _cell_luma_vector(viewport))
        self._fp_pos = (0, 0)
        return self.room_no

    def _match_room(self, viewport) -> int | None:
        """The archived room whose entry fingerprint this frame matches,
        or None. Closest match wins, gated by ROOM_MATCH_MAX_DIFF."""
        if viewport is None:
            return None
        fingerprint = _cell_luma_vector(viewport)
        best_no, best_diff = None, None
        for room_no, state in self._rooms.items():
            archived = state["fingerprint"]
            if archived is None:
                continue
            diff = (sum(abs(a - b) for a, b in zip(fingerprint, archived))
                    / len(fingerprint))
            if best_diff is None or diff < best_diff:
                best_no, best_diff = room_no, diff
        if best_diff is not None and best_diff <= ROOM_MATCH_MAX_DIFF:
            return best_no
        return None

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
