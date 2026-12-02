"""Long-horizon LIBERO-10 task definitions and reviewed exceptions."""

from __future__ import annotations


from .rules.reach import LIFT_HEIGHT


TABLE_RELEASE_TASK = (
    "libero_10",
    "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate",
)


TABLE_RELEASE_GOAL = ("on", "chocolate_pudding_1", "living_room_table_plate_right_region")


LIFT_HEIGHT_OVERRIDES = {
    TABLE_RELEASE_TASK: .01,
}


WALL_OR_HANDLE_MUG_TASK = (
    "libero_10",
    "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate",
)


WALL_OR_HANDLE_MUG_TASKS = frozenset({
    WALL_OR_HANDLE_MUG_TASK,
    ("libero_10", "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate"),
})

MUG_HANDLE_CENTROID_TASK = (
    "libero_10",
    "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it",
)


UNORDERED_STOVE_TASK = (
    "libero_10", "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it"
)


SETTLED_DRAWER_TASK = (
    "libero_10",
    "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it",
)


SETTLED_MOKA_TASK = (
    "libero_10", "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove"
)


def lift_height_for_task(suite, task):
    """L09 uses 1 cm; every other task retains the default 5 cm lift."""
    return LIFT_HEIGHT_OVERRIDES.get((suite, task), LIFT_HEIGHT)


def build_task(task, goals, **bindings):
    """Build LIBERO-10 multi-goal tasks with the exceptions declared here."""
    from .common import _build_task_graph

    return _build_task_graph("libero_10", task, goals, **bindings)
