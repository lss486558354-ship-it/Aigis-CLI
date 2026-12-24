"""Stable codes for user-visible daemon messages.

Every fixed message that can reach the UI is emitted as a code plus scalar
parameters, with the raw Chinese text kept for logs and older clients. The app
locale catalog renders ``daemon.<code>`` for display; runtime data (paths,
commands, tool names) stays in the parameters and is never machine-translated.

Gate decisions already carry ``aigisCode`` for the X-Ray approval flow. The
``aigisMessage`` payload added here is the localization contract and is kept
separate so existing gate codes and their UI labels do not change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MessageParams = dict[str, str | int | float | bool]

# The Chinese templates are the raw/fallback text. The app catalog mirrors
# them under ``daemon.<code>`` for the zh-CN display and provides en-US text.
MESSAGES: dict[str, str] = {
    # -- gate decisions -----------------------------------------------------
    "gate.memory_broker": (
        "Aigis: 跨项目记忆请求已交由记忆代理校验。"
        "只有人类明确共享的条目可列出，读取仍需当前轮次的人工授权。"
    ),
    "gate.team_guard_propose": (
        "Aigis: Team Guard 提案创建交由本机仅创建代理校验；"
        "目标必须是已注册项目。创建不是审批，AI 不能预览、"
        "批准或应用提案。"
    ),
    "gate.team_guard_read_only": "Aigis: 附加项目只读，不能创建 Team Guard 提案。",
    "gate.trace_tool": (
        "Aigis: 轨迹检索请求已交由本机只读代理校验。"
        "只返回当前会话的 anchor 元数据，不返回用户消息、工具结果或文件内容原文。"
    ),
    "gate.trace_read_only": "Aigis: 附加项目只读，不能使用轨迹检索。",
    "gate.no_active_turn": "Aigis: no active turn; write gate is closed.",
    "gate.unknown_mcp_tool": (
        "Aigis: 未登记的 MCP 工具已拒绝。"
        "只有显式登记的 MCP 工具可以通过门禁。"
    ),
    "gate.unknown_tool": (
        "Aigis: 未登记的工具已拒绝。"
        "新增工具必须先在门禁中完成分类和安全评审。"
    ),
    "gate.read_only_project": (
        "Aigis: this attached project is read-only. "
        "{tool} is blocked by the daemon, even if a write lease exists."
    ),
    "gate.archive_pending": (
        "Aigis: 检测到未完成的断点归档（archive_pending=True）。"
        "写入与命令工具已关闭；请人类在安全状态条中确认修复断点。"
        "修复只补归档并清除 pending，不会继续上一轮，也不恢复旧权限。"
    ),
    "gate.read_only_turn": (
        "Aigis: this turn is read-only. "
        "{tool} is blocked until the user authorizes the current turn."
    ),
    "gate.read_only_verify": (
        "Aigis: read-only verification allowed: node --check {path}."
    ),
    "gate.turn_writable": "Aigis: turn {turn} is writable.",
    "gate.turn_writable_command": (
        "Aigis: turn {turn} is writable; {reason}"
    ),
    "gate.command_needs_project": (
        "Aigis: {label} 需要已打开的项目目录才能校验路径。"
    ),
    "gate.file_write_missing_target": "Aigis: file write is missing a target path.",
    "gate.file_write_outside_project": "Aigis: file write is outside the opened project.",
    "gate.network_path_write": (
        "Aigis: 不支持写入 UNC 路径或网络映射盘。"
        "网络项目需要单独的身份与 ACL 设计。"
    ),
    "gate.control_plane_write": (
        "Aigis: 不允许写入项目控制面（Git 元数据、Aigis 状态目录、"
        ".mcp.json 或 .claude/settings*.json）。"
    ),
    "gate.global_config_write": (
        "Aigis: 不允许写入 Aigis/Claude 全局配置或凭证目录"
        "（{root}）。白名单与安全配置只能由人类在界面中修改。"
    ),
    "gate.full_trust_file_write": (
        "Aigis: 全权委托模式生效（turn {turn}）。"
        "文件写入放行，仍会保留修改前快照。"
    ),
    "gate.full_trust_command": (
        "Aigis: 全权委托模式生效（turn {turn}）；"
        "{label} 放行，仍会建立影子快照和执行租约。"
    ),
    "gate.full_trust_tool": "Aigis: 全权委托模式生效（turn {turn}）。",
    "gate.full_trust_command_needs_project": (
        "Aigis: {label} 需要已打开的项目目录才能建立影子快照。"
    ),
    "gate.one_shot_denied": (
        "Aigis: 人类一次性批准的精确命令未通过当前策略：{reason}"
    ),
    "gate.one_shot_allowed": (
        "Aigis: 人类已在 X-Ray 中一次性批准这条精确命令；"
        "本轮其他写入仍需重新授权。"
    ),
    "gate.custom_auto_allowed": (
        "Aigis: 精确命令白名单已启用；"
        "这条人工批准的精确命令在只读轮（turn {turn}）"
        "自动放行。本轮其他写入仍需授权；{label} 仍会建立影子快照和执行租约。"
    ),
    "gate.network_path_read": (
        "Aigis: 不支持读取 UNC 路径或网络映射盘。"
        "网络项目需要单独的身份与 ACL 设计，不能只靠路径字符串授权。"
    ),
    "gate.read_outside_workspace": (
        "Aigis: 读取目标不在当前工作区的项目根内。"
        "Read/Glob/Grep 只能访问当前项目和已注册的附加项目。"
    ),
    "gate.control_plane_read": (
        "Aigis: 不允许读取项目控制面（.git、.aigis/.aegis/"
        ".agentsafe、.mcp.json 或 .claude/settings*.json）。"
        "其中包含门禁凭证、MCP 配置和审计数据，只供 daemon 使用。"
    ),
    "gate.global_config_read": (
        "Aigis: 不允许读取 Aigis/Claude 全局配置或凭证目录"
        "（{root}）。这些路径只供人类界面使用。"
    ),
    "gate.recursive_sensitive_read": (
        "Aigis: 不允许从包含 Aigis/Claude 全局配置的目录做递归读取。"
        "请把项目打开到更具体的工作目录，或改为读取项目内路径。"
    ),
    "gate.session_mismatch": "Aigis: session does not match this gate.",
    "gate.capture_failed_bash": (
        "Aigis: 无法建立Bash影子快照，已拒绝执行（fail closed）：{detail}"
    ),
    "gate.capture_failed_ai_exec": (
        "Aigis: 无法建立AI 执行终端影子快照或执行租约，"
        "已拒绝执行（fail closed）：{detail}"
    ),
    "gate.capture_failed_file": (
        "Aigis: 无法建立{tool} 写入修改前快照，"
        "已拒绝执行（fail closed）：{detail}"
    ),
    "gate.shadow_ai_exec_tool_id": (
        "AI 执行终端 hook 缺少 tool_use_id，无法签发执行租约。"
    ),
    "gate.shadow_ai_exec_command": (
        "AI 执行终端缺少有效命令，无法签发执行租约。"
    ),
    "gate.shadow_lease_write_failed": "无法写入 AI 执行租约：{detail}",
    "gate.shadow_file_tool_id": (
        "文件写入 hook 缺少 tool_use_id，无法建立修改前快照，已拒绝执行。"
    ),
    "gate.shadow_file_path": (
        "文件写入缺少目标路径，无法建立修改前快照，已拒绝执行。"
    ),
    "gate.shadow_file_outside": (
        "文件写入目标无法解析到已打开项目内，无法建立修改前快照，"
        "已拒绝执行。"
    ),
    "gate.shadow_bash_tool_id": (
        "命令执行 hook 缺少 tool_use_id，无法建立影子快照。"
    ),
    "gate.shadow_git_missing": (
        "未找到 Git，无法为可能写入的 Bash 命令建立影子快照；"
        "请安装 Git 或改用 Write/Edit 工具。"
    ),
    "gate.one_shot_project_required": "一次性命令需要已打开的项目目录。",
    "gate.write_lease_revoke_failed": "无法撤销本轮 AI 写入授权：{detail}",
    "gate.write_lease_still_active": (
        "撤销 AI 写入授权失败；本轮仍持有写租约。"
    ),
    # -- bash policy --------------------------------------------------------
    "bash.invalid_project_root": "Aigis: 项目目录无效，Bash 已被拒绝。",
    "bash.sensitive_project_root": (
        "Aigis: 当前项目目录位于受保护的 Aigis/Claude 状态目录内，Bash 不可用。"
    ),
    "bash.empty_command": "Aigis: Bash 命令为空。",
    "bash.command_too_long": "Aigis: Bash 命令过长（上限 {limit} 字符）。",
    "bash.nul_character": "Aigis: Bash 命令包含 NUL 字符。",
    "bash.shell_expansion": (
        "Aigis: Bash 命令不允许变量展开、命令替换或反引号；请使用明确参数。"
    ),
    "bash.here_string": "Aigis: Bash 命令不允许 here-string。",
    "bash.here_document": "Aigis: Bash 命令不允许 here-document。",
    "bash.process_substitution": "Aigis: Bash 命令不允许进程替换。",
    "bash.unclosed_quote": "Aigis: Bash 命令引号不完整：{detail}",
    "bash.too_many_segments": "Aigis: Bash 命令分段过多。",
    "bash.empty_segment": "Aigis: Bash 命令包含空分段。",
    "bash.unsupported_operator": "Aigis: Bash 命令不支持的操作符：{token}",
    "bash.invalid_fd_redirect": "Aigis: Bash 文件描述符重定向格式无效。",
    "bash.redirect_missing_target": "Aigis: Bash 重定向缺少目标。",
    "bash.redirect_outside_project": (
        "Aigis: Bash 重定向目标不在项目内或受保护：{target}"
    ),
    "bash.unrecognized_operator": "Aigis: Bash 命令包含无法识别的操作符：{token}",
    "bash.option_path_outside_project": (
        "Aigis: Bash 选项路径不在项目内或受保护：{token}"
    ),
    "bash.too_many_arguments": "Aigis: Bash 命令参数过多。",
    "bash.redirect_missing_command": "Aigis: Bash 重定向缺少命令。",
    "bash.parse_failed": "Aigis: Bash 命令解析失败：{detail}",
    "bash.allowed_read_only": "Aigis: Bash command allowed (read-only).",
    "bash.allowed_project_paths": (
        "Aigis: Bash command allowed with project-scoped paths."
    ),
    "bash.env_override": "Aigis: Bash 命令不允许覆盖环境变量：{name}",
    "bash.missing_executable": "Aigis: Bash 命令缺少可执行程序。",
    "bash.direct_path": "Aigis: Bash 不允许直接执行路径或脚本；请使用白名单命令。",
    "bash.denied_command": "Aigis: Bash 命令不在允许范围内：{command}",
    "bash.cd_single_target": "Aigis: cd 只允许一个项目内目标目录。",
    "bash.cd_outside_project": "Aigis: cd 目标不在当前项目内。",
    "bash.find_action_denied": "Aigis: find 的删除/执行/输出动作被拒绝。",
    "bash.rg_pre_denied": "Aigis: rg 的 --pre 执行选项被拒绝。",
    "bash.sort_output_redirect": "Aigis: sort 输出文件请使用项目内重定向。",
    "bash.sort_compress_program": (
        "Aigis: sort 的 --compress-program 会执行外部程序，已拒绝。"
    ),
    "bash.diff_output_redirect": "Aigis: diff 输出文件请使用项目内重定向。",
    "bash.date_set_denied": "Aigis: date 不允许修改系统时间。",
    "bash.hostname_write_denied": (
        "Aigis: hostname 只允许读取，不允许修改主机名。"
    ),
    "bash.tree_output_redirect": "Aigis: tree 输出文件请使用项目内重定向。",
    "bash.file_compile_denied": "Aigis: file -C 写入编译数据库被拒绝。",
    "bash.python_inline_denied": (
        "Aigis: Python 内联代码或 stdin 脚本被拒绝；请运行项目内脚本或模块。"
    ),
    "bash.node_inline_denied": (
        "Aigis: Node 内联代码或 stdin 脚本被拒绝；请运行项目内脚本。"
    ),
    "bash.deno_eval_denied": "Aigis: deno eval/repl 被拒绝。",
    "bash.ruby_inline_denied": "Aigis: Ruby 内联代码被拒绝。",
    "bash.php_inline_denied": "Aigis: PHP 内联代码被拒绝。",
    "bash.perl_inline_denied": "Aigis: Perl 内联代码被拒绝。",
    "bash.read_path_outside_project": "Aigis: Bash 路径参数不在项目内：{path}",
    "bash.write_path_outside_project": (
        "Aigis: {command} 的路径参数不在项目内或指向受保护目录。"
    ),
    "bash.developer_path_outside_project": (
        "Aigis: Bash 路径参数不在项目内或受保护：{path}"
    ),
    "bash.unknown_command": "Aigis: Bash 命令不在白名单中：{command}",
    "bash.git_global_option_denied": "Aigis: git 全局选项不在允许范围内：{option}",
    "bash.git_missing_subcommand": "Aigis: git 缺少子命令。",
    "bash.git_subcommand_denied": "Aigis: git {subcommand} 不在允许范围内。",
    "bash.git_subcommand_unknown": "Aigis: git 子命令不在白名单中：{subcommand}",
    "bash.git_write_no_glob": "Aigis: git 写入命令不接受通配符或花括号展开。",
    "bash.git_option_denied": "Aigis: git 选项被拒绝：{option}",
    "bash.git_path_outside_project": "Aigis: git 路径参数不在项目内：{path}",
    "bash.custom_command_allowed": (
        "Aigis: 自定义精确命令已允许；本轮需要写入授权，"
        "并受项目内路径与受保护目录约束。"
    ),
    # -- custom command editor ---------------------------------------------
    "custom.empty_command": "命令为空。",
    "custom.command_too_long": "命令过长（上限 {limit} 字符）。",
    "custom.control_character": (
        "命令不能包含换行或控制字符；一次只能添加一条命令。"
    ),
    "custom.shell_expansion": "不允许变量展开、命令替换或反引号。",
    "custom.shell_operators": "不允许管道、重定向、命令分隔符或子 shell。",
    "custom.glob": "不允许通配符或花括号展开。",
    "custom.parse_failed": "命令解析失败：{detail}",
    "custom.too_many_arguments": "参数过多（上限 {limit} 个）。",
    "custom.empty_argument": "不允许空参数。",
    "custom.argument_too_long": "单个参数过长。",
    "custom.invalid_executable": "可执行文件名无效。",
    "custom.direct_path": (
        "不允许直接执行项目内路径或脚本；只能使用 PATH 中的命令名。"
    ),
    "custom.env_assignment": "不允许以环境变量赋值开头。",
    "custom.denied_extension": (
        "出于安全考虑，不允许添加 {extension} 脚本或安装包。"
    ),
    "custom.builtin_managed": (
        "该命令由内置策略管理。内置策略拒绝的命令不能用自定义规则放宽；"
        "内置已允许的命令无需添加。"
    ),
    "custom.not_found": "在 PATH 中找不到该可执行文件。",
    "custom.unresolved_executable": "无法确认可执行文件位置。",
    "custom.resolved_denied_extension": (
        "该可执行文件类型不允许加入自定义白名单。"
    ),
    "custom.inside_project": (
        "可执行文件位于当前项目内，不能通过自定义白名单执行。"
    ),
    "custom.sensitive_path": "可执行文件位于受保护的 Aigis/Claude 目录。",
    "custom.argument_control_character": "参数不能包含控制字符。",
    "custom.path_outside_project": "参数路径不在项目内或受保护：{path}",
    # -- turn runtime -------------------------------------------------------
    "turn.usage_record_failed": "用量记录失败：{detail}",
    "turn.route_health_record_failed": "路由健康状态记录失败：{detail}",
    "turn.end_turn_failed": "end_turn failed: {detail}",
    "turn.send_failed": "failed to send message: {detail}",
    "turn.fallback_failed": "自动降级到 {profile} 失败：{detail}",
    # -- Team Guard proposals ----------------------------------------------
    "proposal.path_not_string": "提案路径必须是字符串。",
    "proposal.path_empty": "提案路径不能为空。",
    "proposal.path_too_long": "提案路径过长。",
    "proposal.path_not_relative": "提案路径必须是目标项目内的相对路径。",
    "proposal.path_drive": "提案路径不能包含盘符。",
    "proposal.path_empty_segment": "提案路径不能包含空段、'.' 或 '..'。",
    "proposal.path_trailing": "提案路径的段不能以空格或点结尾。",
    "proposal.path_invalid_chars": "提案路径包含非法字符。",
    "proposal.path_reserved": "提案路径使用了 Windows 保留名。",
    "proposal.target_root_empty": "目标项目路径不能为空。",
    "proposal.target_network": "不支持网络路径或映射盘作为提案目标。",
    "proposal.target_missing": "目标项目目录不存在。",
    "proposal.target_sensitive": (
        "目标项目位于 Aigis/Claude 全局配置或凭证目录内，已拒绝。"
    ),
    "proposal.path_outside_target": "提案路径解析后不在目标项目内：{path}",
    "proposal.path_control_plane": "提案不能修改项目控制面：{path}",
    "proposal.path_sensitive": (
        "提案路径位于 Aigis/Claude 全局配置或凭证目录内：{path}"
    ),
    "proposal.text_not_string": "{label}必须是字符串。",
    "proposal.id_empty": "{label}为空或过长。",
    "proposal.text_empty": "{label}不能为空。",
    "proposal.text_too_long": "{label}过长。",
    "proposal.text_control": "{label}包含控制字符。",
    "proposal.text_bidi": "{label}包含双向文本控制字符。",
    "proposal.text_credentials": (
        "{label}疑似包含凭证，已拒绝创建（{names}）。"
    ),
    "proposal.file_check_failed": "无法检查目标文件：{detail}",
    "proposal.target_not_file": "目标路径不是普通文件。",
    "proposal.file_read_failed": "无法读取目标文件：{detail}",
    "proposal.base_too_large": "目标文件超过提案允许的大小上限。",
    "proposal.base_binary": "目标文件是二进制，不能作为文本提案。",
    "proposal.base_not_utf8": "目标文件不是 UTF-8 文本。",
    "proposal.content_not_text": (
        "提案内容必须是文本：{path}（本阶段不支持删除文件）。"
    ),
    "proposal.content_too_large": "提案内容超过单文件上限：{path}",
    "proposal.content_nul": "提案内容包含 NUL 字节：{path}",
    "proposal.content_credentials": (
        "提案内容疑似包含凭证，已拒绝创建：{path}（{names}）。"
        "请改用占位符，并由目标项目的人类另行配置。"
    ),
    "proposal.files_not_list": "提案文件必须是列表。",
    "proposal.files_empty": "提案至少需要一个文件。",
    "proposal.files_too_many": "提案文件数超过上限（{limit}）。",
    "proposal.file_not_object": "每个提案文件必须是对象。",
    "proposal.file_unknown_field": "提案文件包含未知字段。",
    "proposal.file_duplicate": "提案包含重复路径：{path}",
    "proposal.total_too_large": "提案总内容超过大小上限。",
    "proposal.db_locked": "提案库已被另一个 Aigis 进程占用。",
    "proposal.store_locked": "提案库已被当前进程中的另一个实例占用。",
    "proposal.not_found": "提案不存在。",
    "proposal.ttl_invalid": "提案有效期无效。",
    "proposal.no_change": "提案内容与目标文件相同，无需变更：{path}",
    "proposal.status_unknown": "未知的提案状态。",
    "proposal.limit_not_int": "limit 必须是整数。",
    "proposal.limit_out_of_range": "limit 超出范围。",
    "proposal.reject_reason_empty": "拒绝原因不能为空。",
    "proposal.reject_reason_too_long": "拒绝原因过长。",
    "proposal.expired_reject": "提案已过期，不能拒绝。",
    "proposal.reject_not_pending": "只有待审阅的提案可以拒绝。",
    "proposal.reject_conflict": "提案状态已变化，不能拒绝。",
    "proposal.preview_wrong_target": "提案不属于这个目标项目。",
    "proposal.preview_status": "该状态的提案不能预览。",
    "proposal.apply_writer_required": "应用提案需要目标侧 writer。",
    "proposal.expired_apply": "提案已过期，不能应用。",
    "proposal.apply_in_progress": "提案正在应用中，不能重复应用。",
    "proposal.apply_failed_no_retry": (
        "提案应用已失败，不能重试；请人工核对目标文件后重新创建提案。"
    ),
    "proposal.apply_not_pending": "只有待审阅的提案可以应用。",
    "proposal.expected_sha_mapping": (
        "expected_content_sha256 必须是路径到哈希的映射。"
    ),
    "proposal.review_hash_mismatch": (
        "审阅哈希与提案文件不一致，请重新预览后再应用。"
    ),
    "proposal.content_tampered": (
        "提案内容与审阅哈希不一致，拒绝应用：{paths}"
    ),
    "proposal.apply_credentials": (
        "提案内容命中凭证扫描，已拒绝应用：{path}。"
    ),
    "proposal.base_changed": "基准已变化，拒绝应用：{paths}",
    "proposal.apply_state_changed": "提案状态已变化，未能开始应用。",
    "proposal.writer_failed": "应用失败：{detail}",
    "proposal.writer_incomplete": "目标 writer 未能完成应用。",
    "proposal.apply_completed_conflict": (
        "应用已完成，但提案状态已变化；请人工核对目标文件。"
    ),
    "proposal.apply_completed_state_changed": (
        "应用已完成，但提案状态在应用期间被改变；"
        "请人工核对目标文件，不能假装已记录成功。"
    ),
    "proposal.apply_failed_conflict": (
        "应用失败，但提案状态已变化；请人工核对目标文件。"
    ),
    # -- handoff export -----------------------------------------------------
    "handoff.symlink_output": "输出目录不能是符号链接或目录联接。",
    "handoff.output_is_project_root": "输出目录不能是项目根目录本身。",
    "handoff.output_outside_project": "输出目录必须位于项目根内。",
    "handoff.output_not_directory": "输出路径不是目录：{path}",
    "handoff.output_in_state_dir": "不能把 handoff 写进 {name} 状态目录。",
    "handoff.output_in_git": "不能把 handoff 写进 .git。",
    "handoff.invalid_database": (
        "数据库缺少 conversations 表；不是有效的 Aigis 会话库。"
    ),
    "handoff.conversation_not_found": "没有找到指定的会话记录。",
    "handoff.no_conversation": "没有找到会话记录。",
    "handoff.project_missing": "项目目录不存在：{path}",
    "handoff.turn_invalid": "--turn 必须是正整数。",
    "handoff.database_missing": (
        "找不到会话数据库：{path}。"
        "请先用 Aigis 打开项目并完成至少一轮对话。"
    ),
    "handoff.database_open_failed": "无法只读打开会话数据库：{detail}",
    "handoff.target_exists": "目标已存在且不是生成文件，未覆盖：{path}",
    "handoff.check_conflict": (
        "--check 不能与 --conversation-id、--turn、--force 或 --now 同时使用。"
    ),
    # -- Team Guard target-side writer --------------------------------------
    "team_guard.writer.target_invalid": "目标项目路径无效。",
    "team_guard.writer.target_mismatch": "提案目标与当前项目不一致。",
    "team_guard.writer.context_invalid": "提案应用上下文无效。",
    "team_guard.writer.files_invalid": "提案文件列表无效。",
    "team_guard.writer.read_only": "目标项目是只读的，不能应用提案。",
    "team_guard.writer.turn_active": "当前 turn 正在运行，结束后才能应用提案。",
    "team_guard.writer.write_lease": "AI 本轮仍持有写租约，不能应用提案。",
    "team_guard.writer.full_trust": (
        "全权委托仍然生效；请先收回 Full Trust 再应用提案。"
    ),
    "team_guard.writer.item_invalid": "提案文件项无效。",
    "team_guard.writer.content_not_utf8": (
        "提案内容不是有效的 UTF-8 文本。"
    ),
    "team_guard.writer.hash_mismatch": "提案内容与审阅哈希不一致。",
    "team_guard.writer.content_credentials": (
        "提案内容命中凭证扫描，已拒绝应用。"
    ),
    "team_guard.writer.path_outside": "提案路径不在当前项目内。",
    "team_guard.writer.duplicate_path": "提案包含重复文件路径。",
    "team_guard.writer.protected_path": "提案路径属于受保护目录：{path}",
    "team_guard.writer.control_plane": "提案路径属于项目控制面：{path}",
    "team_guard.writer.linked_path": (
        "提案路径经过符号链接或目录联接：{path}"
    ),
    "team_guard.writer.snapshot_unavailable": (
        "目标文件无法建立精确快照：{path}"
    ),
    "team_guard.writer.baseline_changed": "目标文件基线已变化：{path}",
    "team_guard.writer.no_change": "提案内容与当前文件相同：{path}",
    "team_guard.writer.no_effect": "提案没有产生文件变化：{path}",
    "team_guard.writer.snapshot_failed": "提案快照写入失败：{detail}",
    "team_guard.writer.write_failed": "文件写入失败：{path}：{detail}",
    "team_guard.writer.write_failed_rollback": (
        "文件写入失败：{path}：{detail}；回滚失败：{rollback}"
    ),
    "team_guard.writer.ledger_failed": "变更账本写入失败：{detail}",
    "team_guard.writer.ledger_failed_rollback": (
        "变更账本写入失败：{detail}；回滚失败：{rollback}"
    ),
    # -- API route selection ------------------------------------------------
    "routes.exhausted_preflight": (
        "本轮没有可用的 API 路由；请检查配置或稍后重试。"
    ),
    "routes.all_cooling": (
        "所有 API 路由均在冷却，最早约 {seconds} 秒后恢复。本轮未发送。"
    ),
    "routes.probe_throttled": "强制探测过于频繁，请约 {remaining} 秒后再试。",
    "routes.exhausted": "所有可用的 API 路由均已失败或在冷却，本轮结束。",
    "routes.exhausted_recovery": (
        "所有可用的 API 路由均已失败或在冷却；"
        "最早约 {seconds} 秒后恢复。"
    ),
    "turn.session_rebuilt": (
        "Claude session 无法恢复，下一条消息将创建新会话。"
    ),
    "turn.session_rebuilt_manual": (
        "人类已重建本会话的模型上下文；对话记录仍保留，"
        "下一条消息将使用新的 Claude session。"
    ),
    # -- Claude Code compatibility (shown in the access center) ------------
    "main.compat.missing": (
        "未找到 Claude Code CLI；仍可浏览项目和会话，发送消息前请先安装。"
    ),
    "main.compat.strict_mcp": (
        "当前 Claude Code 不支持 --strict-mcp-config，"
        "无法封闭项目 .mcp.json；已阻止发送新消息。请升级 Claude Code。"
    ),
    "main.compat.setting_sources": (
        "当前 Claude Code 不支持 --setting-sources，"
        "无法隔离用户级 settings hooks；已阻止发送新消息。请升级 Claude Code。"
    ),
    "main.compat.unknown_version": (
        "无法读取 Claude Code 版本；门禁会继续启用兼容模式，请在接入中心检查安装。"
    ),
    "main.compat.too_old": (
        "Claude Code {detected} 低于最低支持版本 {minimum}。"
        "Hook 门禁可能无法可靠启动，已阻止发送新消息；请升级 Claude Code。"
    ),
    "main.compat.degraded": (
        "Claude Code {detected} 可使用，但低于推荐版本 {recommended}。"
        "hook 启动失败时无法强制阻断；建议升级。"
    ),
    "main.compat.supported": "Claude Code {detected} 版本受支持。",
    "main.compat.cli_missing": (
        "找不到 Claude Code CLI；请先安装，或在接入中心重新检测。"
    ),
    # -- daemon-side validation and busy states ----------------------------
    "main.compaction.mode": "自动压缩模式必须是 inherit、enabled 或 disabled。",
    "main.compaction.window_type": "压缩窗口必须是 auto 或整数 token 数。",
    "main.compaction.window_range": (
        "压缩窗口必须在 {minimum} 到 {maximum} tokens 之间。"
    ),
    "main.mcp.integrity": "MCP 配置校验失败：{detail}",
    "main.busy.restart": "当前 turn 尚未结束，结束后才能应用新的配置档。",
    "main.busy.turn_active": "当前 turn 尚未结束，请等待 result 事件后再发送。",
    "main.continue.not_available": (
        "快捷继续要求上一轮只读结束且本轮请求写入；当前条件不满足。"
    ),
    "main.busy.rebuild_session": (
        "当前 turn 尚未结束，结束后才能重建模型上下文。"
    ),
    "main.busy.team_guard_apply": (
        "Team Guard 正在应用提案，完成前不能开始新的 turn。"
    ),
    "main.busy.recovery": "当前 turn 尚未结束，结束后才能修复断点。",
    # -- checkpoint recovery ----------------------------------------------
    "checkpoint.no_task": "当前没有 LongRun 任务状态，无法修复断点。",
    "checkpoint.no_pending": "当前没有待归档断点，修复未执行。",
    "checkpoint.read_only": "附加项目只读，不能修复断点。",
    "checkpoint.confirm_required": "修复断点需要人类明确确认。",
    "checkpoint.unsupported_params": "修复断点请求包含不支持的参数。",
    "checkpoint.lease_revoke_failed": (
        "无法收回修复前的旧写租约；已中止，pending 保持不变。"
    ),
    "checkpoint.payload_missing": (
        "断点原文在 archive 和 journal 中都不可用；"
        "已保持 pending，不会按猜测降级归档。"
    ),
    "checkpoint.pending_failed": (
        "补归档失败；pending 保持不变，稍后可以重试。"
    ),
    "checkpoint.state_conflict": (
        "补归档期间状态被其他进程修改；已中止。"
        "请先停止其他写入者，再重试。"
    ),
    "checkpoint.failed": (
        "修复断点时发生未预期错误；pending 保持不变。"
    ),
    "checkpoint.still_pending": (
        "补归档结束后状态仍为 pending；已中止，不会把它当作成功。"
    ),
    "main.oneshot.policy_disabled": "自定义白名单未启用，不能批准一次性命令。",
    "main.oneshot.candidate_stale": (
        "该门禁拒绝已过期或已被处理，请重新执行命令后再试。"
    ),
    "main.oneshot.wrong_conversation": "该门禁拒绝不属于当前会话。",
    "main.oneshot.invalid": "该命令已无法通过白名单校验：{detail}",
    "main.oneshot.mismatch": "候选命令与当前校验结果不一致，已拒绝。",
    "main.oneshot.add_failed": "无法加入人类白名单：{detail}",
    # -- built-in editor ---------------------------------------------------
    "main.human_edit.missing_path": "缺少要保存的文件路径。",
    "main.human_edit.content_not_text": "文件内容必须是文本。",
    "main.human_edit.content_nul": "内置编辑器不能写入 NUL 字节。",
    "main.human_edit.content_not_utf8": "文件内容不是有效的 UTF-8 文本。",
    "main.human_edit.too_large": "文件超过内置编辑器的 {limit} 上限。",
    "main.human_edit.team_guard_apply": (
        "Team Guard 正在应用提案；完成前不能保存编辑器修改。"
    ),
    "main.human_edit.write_lease_active": (
        "AI 本轮仍持有写租约；请先进入编辑模式撤销授权。"
    ),
    "main.human_edit.full_trust_active": (
        "全权委托仍然生效；请先收回 Full Trust 再保存。"
    ),
    "main.human_edit.outside_project": "路径不在当前项目内。",
    "main.human_edit.symlink": "符号链接或目录联接不可通过内置编辑器保存。",
    "main.human_edit.protected": "受保护路径不可通过内置编辑器保存。",
    "main.human_edit.not_regular_file": "内置编辑器只能保存已存在的普通文件。",
    "main.human_edit.read_failed": "无法读取目标文件：{detail}",
    "main.human_edit.snapshot_unavailable": (
        "目标文件无法建立精确快照（二进制、超大或不可读），"
        "不能通过内置编辑器保存。"
    ),
    "main.human_edit.target_not_utf8": (
        "目标文件不是有效的 UTF-8 文本，不能通过内置编辑器保存。"
    ),
    "main.human_edit.missing_baseline": "缺少编辑基线哈希。",
    "main.human_edit.conflict": "磁盘文件已被其他程序修改；请重新加载后再保存。",
    # -- retry, focus and project-scoped switches --------------------------
    "main.retry.read_only": "附加项目只读，不能批准一次性命令。",
    "main.retry.candidate_missing": "缺少候选命令。",
    "main.oneshot.confirm_required": "一次性命令需要人类确认标记。",
    "main.focus.path_invalid": "聚焦项目路径格式无效。",
    "main.focus.absolute_required": "聚焦项目必须是绝对路径。",
    "main.focus.resolve_failed": "聚焦项目路径无效：{detail}",
    "main.focus.not_registered": "聚焦项目未在工作区中注册。",
    "main.focus.missing": "聚焦项目目录不存在或不可访问。",
    "main.auto_allow.not_bool": "自动放行开关必须是布尔值。",
    "main.auto_allow.read_only": "附加项目只读，不能开启精确命令自动放行。",
    "main.auto_allow.policy_not_editable": (
        "自定义白名单不可编辑，不能开启精确命令自动放行。"
    ),
    "main.memory.read_only_manage": "附加项目只读，不能管理跨项目记忆。",
    "main.memory.store_unavailable": "记忆存储不可用。",
    "main.memory.read_only_broker": "附加项目只读，跨项目记忆不可用。",
    "main.memory.broker_unavailable": "跨项目记忆代理不可用。",
    "main.memory.enabled_not_bool": "跨项目记忆开关必须是布尔值。",
    "main.memory.shareable_not_bool": "shareable 必须是布尔值。",
    # -- Team Guard proposal broker ----------------------------------------
    "team_guard.broker.init_unavailable": "Team Guard 不可用：{detail}",
    "team_guard.broker.no_user_data": "Team Guard 未配置用户数据目录。",
    "team_guard.broker.store_init_failed": "Team Guard 提案库不可用：{detail}",
    "team_guard.broker.store_unavailable": "Team Guard 提案库不可用。",
    "team_guard.broker.status_read_failed": (
        "Team Guard 状态读取失败：{detail}"
    ),
    "team_guard.broker.target_not_string": "目标项目必须是字符串。",
    "team_guard.broker.target_is_path": (
        "目标项目必须是已注册项目的名称或 id，不能是路径。"
    ),
    "team_guard.broker.target_unregistered": (
        "目标项目未在 Aigis 工作区注册；不接受路径。"
    ),
    "team_guard.broker.target_ambiguous": (
        "多个已注册项目匹配该名称，请改用项目 id。"
    ),
    "team_guard.broker.target_missing": "目标项目目录不存在或不可访问。",
    "team_guard.broker.request_not_object": "提案请求必须是对象。",
    "team_guard.broker.closing_create": "daemon 正在关闭，不能创建提案。",
    "team_guard.broker.read_only_create": (
        "附加项目只读，不能发起 Team Guard 提案。"
    ),
    "team_guard.broker.missing_conversation": "缺少来源会话。",
    "team_guard.broker.conversation_not_found": "来源会话不存在。",
    "team_guard.broker.pending_limit": (
        "目标项目的待审阅提案过多，请先由人类处理。"
    ),
    "team_guard.broker.status_invalid": "提案状态无效。",
    "team_guard.broker.limit_not_int": "limit 必须是整数。",
    "team_guard.broker.missing_proposal_id": "缺少提案 id。",
    "team_guard.broker.proposal_not_found": "提案不存在。",
    "team_guard.broker.hash_required": (
        "应用提案必须带上审阅时看到的 content_sha256。"
    ),
    "team_guard.broker.read_only_apply": "附加项目只读，不能应用提案。",
    "team_guard.broker.full_trust_active": (
        "全权委托仍然生效；请先收回 Full Trust 再应用提案。"
    ),
    "team_guard.broker.closing_apply": "daemon 正在关闭，不能应用提案。",
    "team_guard.broker.applying": "提案正在应用中，不能重复应用。",
    "team_guard.broker.turn_active": "存在运行中的 turn；结束后才能应用提案。",
    "team_guard.broker.write_lease": "AI 仍持有写租约，不能应用提案。",
    # -- handoff control channel -------------------------------------------
    "main.handoff.conversation_invalid": "会话标识无效。",
    "main.handoff.read_only": (
        "附加项目只读；交接物必须归属唯一的可写项目根，不能导出。"
    ),
    "main.handoff.unsafe_path": "交接目录位于受保护路径，不能导出。",
    "main.handoff.unsafe_check_path": "交接目录位于受保护路径，不能核对。",
    "main.handoff.turn_running": (
        "当前 turn 运行中，不能导出半轮交接包；结束后重试。"
    ),
    "main.handoff.read_only_check": (
        "附加项目只读；只能核对唯一的可写项目根。"
    ),
    "main.handoff.unsupported_params": "请求包含不支持的参数。",
    "main.change_record.write_failed": (
        "{tool} 已执行，但变更记录保存失败：{detail}"
    ),
    "main.shadow.readonly_pass": (
        "Bash 只读命令影子快照不可用，本次按只读命令放行：{detail}"
    ),
    "main.capture.shadow_missing": (
        "命令已执行，但找不到修改前影子快照；"
        "本次改动未能写入变更记录，请在外部修改中核对。"
    ),
    "main.capture.shadow_failed": (
        "命令已执行，但间接文件改动捕获失败；"
        "本次改动没有写入变更记录：{detail}"
    ),
    "main.capture.file_limit": (
        "命令更改了 {total} 个文件，超过单次记录上限 {limit}；"
        "本次只记录前 {limit} 个文件，整组回退已禁用。"
    ),
    "main.capture.snapshot_limit": (
        "改动快照总量超过上限；已记录文件路径，但本次整组回退已禁用。"
    ),
    "main.capture.file_snapshot_missing": (
        "{tool} 已执行，但找不到修改前快照；"
        "本次改动未能写入变更记录，请在外部修改中核对。"
    ),
    "main.capture.completion_missing": (
        "{tool} 已修改 {path}，但没有收到完成事件；"
        "本次改动未写入变更记录，请在外部修改中核对。"
    ),
    # -- cross-project memory broker ---------------------------------------
    "memory.audit_failed": "记忆审计写入失败，已拒绝本次读取。",
    "memory.disabled": "跨项目记忆未启用。",
    "memory.request_missing": "审批请求不存在或已过期。",
    "memory.request_handled": "审批请求已经处理。",
    "memory.turn_changed": "当前轮次已变化，请让 AI 重新请求。",
    "memory.source_revoked": "来源项目已取消共享或条目已删除。",
    "memory.grant_missing": "读取授权不存在或已过期。",
    # -- full trust ---------------------------------------------------------
    "full_trust.confirm_phrase": "确认短语不正确，必须手动输入「{phrase}」。",
    "full_trust.native_dialog": "必须使用系统原生确认对话框。",
    "full_trust.missing_conversation": "缺少会话 ID。",
    "full_trust.missing_project": "缺少项目目录。",
    "full_trust.missing_claude_version": "未检测到受支持的 Claude Code 版本。",
    "full_trust.already_active": (
        "全权委托模式已开启，不能重复开启或延长；请先收回，再重新确认。"
    ),
    "full_trust.read_only": "附加项目只读，不能开启全权委托模式。",
    "full_trust.version_required": (
        "全权委托模式要求 Claude Code 版本为 supported；"
        "当前状态为 {status}。"
    ),
    # -- custom exact-command policy ---------------------------------------
    "custom_policy.duplicate": "该精确命令已经在自定义白名单中。",
    "custom_policy.rule_limit": (
        "自定义白名单最多 {limit} 条；请先删除不再需要的规则。"
    ),
    "custom_policy.missing_rule_id": "缺少要删除的规则。",
    "custom_policy.rule_not_found": "规则不存在，可能已被删除。",
    "custom_policy.nothing_to_undo": "没有可撤销的白名单修改。",
    "custom_policy.undo_invalid_rule": (
        "无法撤销：旧规则已不再通过当前校验（{detail}）"
    ),
    "custom_policy.undo_limit": "无法撤销：旧版本超过 {limit} 条规则。",
    "custom_policy.load_error": (
        "策略文件无法读取，已暂时禁止修改；"
        "请先在数据目录中修复或备份该文件。"
    ),
    "custom_policy.path_unresolved": (
        "无法确认策略文件路径，自定义白名单已停用。"
    ),
    "custom_policy.inside_project": (
        "策略文件位于当前项目内且未被识别为受保护目录；"
        "为防止 Agent 自行扩大权限，自定义白名单已停用。"
    ),
    "custom_policy.disabled": "自定义白名单未启用。",
    "custom_policy.write_symlink": "策略文件不能是符号链接。",
    "custom_policy.file_symlink": "策略文件不能是符号链接",
    "custom_policy.file_unreadable": "无法读取策略文件：{detail}",
    "custom_policy.file_too_large": "策略文件过大",
    "custom_policy.not_loaded": "自定义白名单未生效：{detail}",
    "custom_policy.parse_failed": "策略文件无法解析，自定义规则未生效。",
    "custom_policy.invalid_format": "策略文件格式无效，自定义规则未生效。",
    "custom_policy.invalid_history": "忽略了一个格式无效的历史版本。",
    "custom_policy.invalid_rule_list": "忽略了一个格式无效的规则列表。",
    "custom_policy.invalid_rule": "忽略 {label} 中的无效规则。",
    "custom_policy.invalid_rule_validation": "忽略 {label} 中未通过校验的规则。",
    # -- file and turn revert ----------------------------------------------
    "revert.busy": "当前 turn 正在运行，结束后才能回退。",
    "revert.team_guard_busy": "Team Guard 正在应用提案；完成前不能回退。",
    "revert.no_snapshot": (
        "该记录没有可回退的精确字节快照；旧版记录、二进制/超大文件"
        "或同组文件不完整时无法回退。"
    ),
    "revert.group_no_snapshot": "该组中至少一个文件没有精确字节快照，整组无法安全回退。",
    "revert.path_outside": "变更路径不在当前项目内，无法回退。",
    "revert.path_protected": "变更路径现在指向受保护目录，无法回退。",
    "revert.duplicate_path": "整组回退包含重复文件路径，已拒绝执行。",
    "revert.old_snapshot_missing": "旧版本字节快照缺失，无法精确回退。",
    "revert.group_too_large": "整组回退的数据量超过上限，请分组处理或手动恢复。",
    "revert.current_unreadable": (
        "当前文件不可读取、是二进制文件或超过快照上限，无法安全回退。"
    ),
    "revert.conflict_after_change": (
        "该记录中的文件在这条更改之后已经发生变化。继续回退会覆盖当前内容。"
    ),
    "revert.selection_not_array": "selected_paths 和 selected_groups 必须是数组。",
    "revert.path_not_string": "文件路径必须是字符串。",
    "revert.path_not_in_turn": "文件不在本轮变更中：{path}",
    "revert.group_id_not_string": "原子组 id 必须是字符串。",
    "revert.unknown_group": "未知原子组：{group}",
    "revert.group_conflict": "该多文件命令组中存在冲突或阻塞文件，整组不能部分回退。",
    "revert.atomic_group_required": "多文件 Bash / aigis_exec 命令必须整组回退，不能拆单文件。",
    "revert.changed_after_preview": "预览后文件内容再次变化，已拒绝写入；请刷新预览。",
    "revert.unexpected_unchanged": "预览后文件已回到本轮开始前状态；请刷新预览后重试。",
    "revert.not_revertable": "该文件当前不可回退。",
    "revert.unavailable": "该文件无法安全回退。",
    "revert.multiple_groups": "同一文件属于多个原子组，无法判定整组边界。",
    "revert.incomplete_snapshot": "该文件缺少完整快照，无法安全回退。",
    "revert.old_hash_mismatch": "旧版本快照哈希不一致。",
    "revert.new_hash_mismatch": "本轮最新快照哈希不一致。",
    "revert.path_outside_plan": "变更路径不在当前项目内。",
    "revert.path_protected_plan": "变更路径现在指向受保护目录。",
    "revert.current_unreadable_plan": "当前文件不可读取、是二进制文件或超过快照上限。",
    "revert.turn_too_large": "整轮回退的数据量超过上限，请分组处理或手动恢复。",
    "revert.turn_old_snapshot_missing": "旧版本字节快照缺失。",
    "revert.turn_new_snapshot_missing": "新版本字节快照缺失。",
    "revert.reason.conflict": "当前内容已变化",
    "revert.reason.unavailable": "无法安全回退",
    "revert.reason.unchanged_noop": "当前已等于本轮开始前状态，无需写盘",
    "revert.reason.skipped": "用户未勾选",
    "revert.reason.unchanged": "当前已等于本轮开始前状态。",
    "revert.reason.conflict_detail": "当前内容既不是本轮前状态，也不是本轮最新状态。",
    "revert.reason.read_failed": "读取文件或快照失败：{detail}",
    "revert.reason.group_blocked": "组内存在冲突或阻塞文件，整组不可回退。",
}


@dataclass(frozen=True)
class UserMessage:
    """One user-visible message: stable code, scalar parameters, raw text."""

    code: str
    params: MessageParams
    raw: str

    def public(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code}
        if self.params:
            payload["params"] = dict(self.params)
        return payload


def _scalar(value: object) -> str | int | float:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return value
    return str(value)


def user_message(code: str, **params: object) -> UserMessage:
    """Build a message from the registry, keeping the raw template text."""
    try:
        template = MESSAGES[code]
    except KeyError as exc:
        raise KeyError(f"unknown user message code: {code}") from exc
    scalars = {name: _scalar(value) for name, value in params.items()}
    raw = template.format(**scalars) if scalars else template
    return UserMessage(code=code, params=scalars, raw=raw)


def message_from_public(payload: object) -> UserMessage | None:
    """Rebuild a message from a stored ``{code, params}`` payload."""
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    if not isinstance(code, str):
        return None
    params = payload.get("params")
    try:
        return user_message(code, **(params if isinstance(params, dict) else {}))
    except KeyError:
        return None


def message_of(exc: BaseException) -> UserMessage | None:
    """Return the message attached to an exception, if any."""
    message = getattr(exc, "user_message", None)
    return message if isinstance(message, UserMessage) else None


def tag_message(exc: Exception, message: UserMessage) -> Exception:
    """Attach a message to an existing exception without changing its type."""
    exc.user_message = message  # type: ignore[attr-defined]
    return exc
