# Third-Party Notices

## Agent-LongRun-Framework runtime core

The following MIT-licensed modules are vendored under `aigis_cli/_longrun/` to keep the
turn-scoped write gate self-contained:

- `state_machine.py`
- `workflow_manager.py`
- `memory_client.py`

License: MIT. See `aigis_cli/_longrun/LICENSE`.

## Agent-LongRun-Framework TTS mode

`aigis_cli/native_agent/tts.py` and the pre-generated fixed clips under
`aigis_cli/native_agent/audio/` are adapted from Agent-LongRun-Framework's
`tts.py` / `skills/longrun-tts/audio/` under the MIT License. Aigis CLI changes
the defaults (TTS off until `/tts-on`), stores state in `<project>/.aigis/`, and
lets Aigis GUI's own voice broadcast take priority when running inside the GUI.

License: MIT. See `aigis_cli/native_agent/audio/LICENSE`.
