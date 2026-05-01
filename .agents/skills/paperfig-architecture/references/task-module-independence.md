# Task Module Independence

Manage all research visualization task types in one repository only as a project-level convenience.

Each task type is an independent visualization module. `classification`, `segmentation`, `reconstruction`, and future task modules must not depend on each other or share implementation through a cross-task public layer.

Do not introduce a top-level `core`, `common`, `shared`, or equivalent shared module for task logic at this stage.

Allow moderate duplicated code between task modules when duplication keeps module ownership clear and avoids premature abstraction.

Each task module may later own its own `config`, `io`, `plots`, `metrics`, `export`, `pipeline`, and `cli` code inside its task package.

Keep the top-level CLI limited to mounting task module entry points. It must not contain task-specific visualization, metric, input, or export behavior.
