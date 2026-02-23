# E2ESDF 專案目錄樹（摘要）

```
E2ESDF/
├ README.md
├ scripts/
│ ├ list_envs.py
│ ├ random_agent.py
│ ├ zero_agent.py
│ └ rsl_rl/
│     ├ cli_args.py
│     ├ play.py
│     └ train.py
├ source/
│ └ E2ESDF/
│     ├ pyproject.toml
│     ├ setup.py
│     ├ config/
│     │ └ extension.toml
│     ├ docs/
│     │ └ CHANGELOG.rst
│     └ E2ESDF/
│         ├ __init__.py
│         ├ ui_extension_example.py
│         └ tasks/
│             ├ __init__.py
│             └ direct/            # 任務子資料夾（目前空或後續新增）
├ .vscode/
│ ├ tools/
│ │ ├ launch.template.json
│ │ ├ settings.template.json
│ │ └ setup_vscode.py
│ ├ extensions.json
│ ├ tasks.json
│ └ .gitignore
├ .dockerignore
├ .flake8
├ .gitattributes
├ .gitignore
├ .pre-commit-config.yaml
└ .git/                       # Git 版本控制資料
```

