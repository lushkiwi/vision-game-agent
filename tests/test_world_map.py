"""Dead-reckoned per-room tile map built from scroll estimates — the
harness-owned spatial memory the 12B cannot keep for itself."""

from core.memory import WorldTracker


def row(rendered: str, n: int) -> str:
    """Row n (1-based grid row) of the rendered map, without its label."""
    return rendered.splitlines()[n][3:]


class TestTracking:
    def test_starts_at_origin_room_one(self):
        t = WorldTracker()
        assert t.room_no == 1
        assert (t.x, t.y) == (0, 0)
        assert (0, 0) in t.visited

    def test_advance_marks_straight_path_visited(self):
        t = WorldTracker()
        t.advance(2, 0)
        assert (t.x, t.y) == (2, 0)
        assert {(0, 0), (1, 0), (2, 0)} <= t.visited

    def test_advance_diagonal_marks_endpoint_only(self):
        t = WorldTracker()
        t.advance(1, 1)
        assert (t.x, t.y) == (1, 1)
        assert (1, 1) in t.visited
        assert (1, 0) not in t.visited

    def test_mark_wall_is_relative_to_position(self):
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_wall(1, 0)
        assert (3, 0) in t.walls

    def test_mark_screen_walls_converts_screen_cells(self):
        # screen cell (col,row) 0-indexed; player pinned at (7,4) = H5
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_screen_walls({(0, 0), (7, 5)})     # A1 and H6 on screen
        assert (-5, -4) in t.walls                # A1 → (2+0-7, 0+0-4)
        assert (2, 1) in t.walls                  # H6 → (2+7-7, 0+5-4)

    def test_mark_examined_reports_repeats(self):
        t = WorldTracker()
        assert t.mark_examined(0, -1) is False     # first look at the tile above
        assert t.mark_examined(0, -1) is True      # session 14: the NES, again
        t.advance(1, 0)
        assert t.mark_examined(-1, -1) is True     # same world tile, new angle

    def test_enter_new_room_resets_map(self):
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_wall(1, 0)
        t.mark_examined(0, -1)
        assert t.enter_new_room() == 2
        assert (t.x, t.y) == (0, 0)
        assert t.visited == {(0, 0)}
        assert t.walls == set()
        assert t.examined == set()
        assert t.room_no == 2


class TestRender:
    def test_player_rendered_at_h5(self):
        rendered = WorldTracker().render_screen_map()
        assert rendered.splitlines()[0].strip() == "ABCDEFGHIJKLMNO"
        assert row(rendered, 5)[7] == "P"          # column H, 0-indexed 7

    def test_wall_and_visited_rendered_relative_to_player(self):
        t = WorldTracker()
        t.advance(2, 0)
        t.mark_wall(1, 0)
        rendered = t.render_screen_map()
        assert row(rendered, 5)[8] == "#"           # wall one tile right: I5
        assert row(rendered, 5)[5] == "."           # origin two tiles left: F5
        assert row(rendered, 5)[7] == "P"

    def test_unknown_tiles_render_question_marks(self):
        rendered = WorldTracker().render_screen_map()
        assert row(rendered, 1) == "?" * 15
        assert len(rendered.splitlines()) == 11     # header + 10 rows

    def test_examined_renders_o_and_wins_over_wall(self):
        t = WorldTracker()
        t.mark_wall(0, -1)            # the object blocks walking
        t.mark_examined(0, -1)        # and has been examined
        assert row(t.render_screen_map(), 4)[7] == "o"   # H4, above the player


def _room_frame(luma: int):
    """A solid 240x160 'room' whose every cell means `luma` — two frames
    differing by more than ROOM_MATCH_MAX_DIFF read as different rooms."""
    from PIL import Image
    return Image.new("RGB", (240, 160), (luma, luma, luma))


def _with_npc_drift(frame):
    """The same room a few minutes later: an NPC sprite moved one tile.
    A 16x16 cell changing by 60 luma shifts the whole-frame mean cell
    difference by only 60/150 = 0.4 — well under the match threshold."""
    drifted = frame.copy()
    from PIL import Image
    drifted.paste(Image.new("RGB", (16, 16), (40, 40, 40)), (96, 64))
    return drifted


class TestRoomReidentification:
    """Session 18 (2026-06-11): the same two rooms were allocated numbers
    2-30 across 29 stair transits, wiping MAP MEMORY each time. Rooms are
    fingerprinted by their entry frame (per-cell mean luma): re-entering
    through the same door reproduces the same camera position, so same-door
    re-entries measured ≤0.1 mean cell difference on the session-18 corpus
    while different rooms measured ≥4.8."""

    def test_reentry_through_same_door_restores_the_map(self):
        t = WorldTracker()
        room_b = _room_frame(150)
        assert t.enter_new_room(room_b) == 2
        t.advance(2, 0)
        t.mark_wall(1, 0)
        t.mark_examined(0, -1)
        walls, visited = set(t.walls), set(t.visited)

        assert t.enter_new_room(_room_frame(100)) == 3      # somewhere else
        assert t.enter_new_room(_with_npc_drift(room_b)) == 2   # back again

        assert t.room_no == 2
        assert t.walls == walls
        assert visited <= t.visited
        assert (2, -1) in t.examined            # examined memory survived
        assert (t.x, t.y) == (0, 0)             # same door = same entry tile

    def test_unrecognized_frame_allocates_a_fresh_number(self):
        t = WorldTracker()
        assert t.enter_new_room(_room_frame(60)) == 2
        assert t.enter_new_room(_room_frame(120)) == 3
        assert t.enter_new_room(_room_frame(180)) == 4

    def test_no_viewport_never_matches(self):
        t = WorldTracker()
        assert t.enter_new_room() == 2
        assert t.enter_new_room() == 3

    def test_room_numbers_are_never_reused(self):
        t = WorldTracker()
        room_b = _room_frame(150)
        assert t.enter_new_room(room_b) == 2
        assert t.enter_new_room(_room_frame(100)) == 3
        assert t.enter_new_room(room_b) == 2
        assert t.enter_new_room(_room_frame(200)) == 4

    def test_seeded_room_one_is_recognized_on_return(self):
        t = WorldTracker()
        start = _room_frame(90)
        t.seed_fingerprint(start)
        t.advance(0, 2)
        assert t.enter_new_room(_room_frame(150)) == 2
        assert t.enter_new_room(_with_npc_drift(start)) == 1
        # restored to where the fingerprint was taken, not to (0, 0):
        # the seed frame was captured at the session-start tile
        assert (t.x, t.y) == (0, 0)

    def test_seed_fingerprint_is_idempotent(self):
        t = WorldTracker()
        t.seed_fingerprint(_room_frame(90))
        t.seed_fingerprint(_room_frame(200))    # already fingerprinted: no-op
        assert t.enter_new_room(_room_frame(150)) == 2
        assert t.enter_new_room(_room_frame(90)) == 1

    def test_revisit_flag_distinguishes_known_rooms(self):
        t = WorldTracker()
        room_b = _room_frame(150)
        t.enter_new_room(room_b)
        assert t.last_entry_was_revisit is False
        t.enter_new_room(_room_frame(100))
        assert t.last_entry_was_revisit is False
        t.enter_new_room(room_b)
        assert t.last_entry_was_revisit is True
