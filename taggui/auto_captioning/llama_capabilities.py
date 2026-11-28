"""
Detection of the options that a given `llama-server` binary supports.

llama.cpp is a fast-moving project: command line options are added, renamed and
removed regularly. TagGUI therefore asks the configured `llama-server` binary
for its `--help` output and only passes options that the binary actually
understands. This keeps TagGUI working with older and newer llama.cpp builds
while still being able to use all optimizations of a recent build (for example
`--spec-type`, `--moe-cache-mib` or `--cors-origins`).

The `--help` output of llama-server lists every option at the start of a line,
followed by its value hint (if any) and the description, for example:

    -fa, --flash-attn [on|off|auto]      set Flash Attention use ...
    --cors-origins ORIGINS               comma-separated list of allowed ...
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

# How long the `--help` probe may take. The probe does not load any model, so
# it normally finishes in a few milliseconds.
PROBE_TIMEOUT_SECONDS = 20
# Options that existed long before TagGUI gained the capability probing. They
# are assumed to be available when the probe fails, so that captioning keeps
# working even if the binary cannot be executed for the probe (for example
# because it is a wrapper script).
BASELINE_OPTIONS = frozenset({
    '--model', '-m', '--mmproj', '-mm', '--host', '--port', '--no-webui',
    '--jinja', '--ctx-size', '-c', '--n-gpu-layers', '-ngl', '--chat-template',
    '--reasoning', '--reasoning-effort', '--threads', '-t', '--batch-size',
    '-b', '--ubatch-size', '-ub', '--parallel', '-np', '--flash-attn', '-fa',
    '--help',
})

# llama.cpp pads the first alias of an option to this width before printing
# the remaining aliases, so the spaces inside an option list never form a run
# of two or more spaces before this column.
_FIRST_ALIAS_COLUMN = 7
# The descriptions in the help output start at this column; option lists that
# are longer than this are printed on their own line.
_HELP_COLUMN = 40
_OPTION_LINE_PATTERN = re.compile(r'^\s{0,3}(-{1,2}[A-Za-z0-9])')
_OPTION_NAME_PATTERN = re.compile(r'(?<![^\s,])-{1,2}[A-Za-z0-9][A-Za-z0-9_-]*')
_SPACE_RUN_PATTERN = re.compile(r' {2,}')


@dataclass
class HelpOptions:
    """The options that were found in a help output."""
    # Option name -> whether the option takes a value.
    options: dict[str, bool] = field(default_factory=dict)
    # Option name -> the value hint, for example `[on|off|auto]` or
    # `none,draft-simple,ngram-mod`.
    value_hints: dict[str, str] = field(default_factory=dict)

    def get_choices(self, name: str) -> set[str]:
        """
        Get the accepted values of an option from its value hint. Returns an
        empty set if the hint is not a comma-separated list of values.
        """
        hint = self.value_hints.get(name, '')
        choices = {choice.strip() for choice in hint.split(',')
                   if choice.strip()}
        if len(choices) < 2:
            return set()
        if not all(re.fullmatch(r'[a-z0-9._-]+', choice)
                   for choice in choices):
            return set()
        return choices


@dataclass
class ServerCapabilities:
    """The command line options supported by one `llama-server` binary."""
    binary_path: str
    is_available: bool
    # Option name -> whether the option takes a value.
    options: dict[str, bool] = field(default_factory=dict)
    # Option name -> the value hint from the help output.
    value_hints: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    help_output: str = ''

    def supports(self, *names: str) -> bool:
        """
        Whether any of the given option names is supported. Aliases can be
        passed to support binaries of different llama.cpp versions, for
        example `supports('--spec-draft-model', '--model-draft')`.
        """
        if not self.is_available:
            return any(name in BASELINE_OPTIONS for name in names)
        return any(name in self.options for name in names)

    def resolve(self, *names: str) -> str | None:
        """
        Get the first supported option name out of `names`, or `None` if none
        of them is supported.
        """
        for name in names:
            if self.supports(name):
                return name
        return None

    def takes_value(self, *names: str) -> bool:
        """
        Whether the first supported option out of `names` takes a value.
        """
        name = self.resolve(*names)
        if name is None:
            return True
        return self.options.get(name, True)

    def get_choices(self, *names: str) -> set[str]:
        """Get the accepted values of the first supported option."""
        name = self.resolve(*names)
        if name is None:
            return set()
        return HelpOptions(self.options,
                           self.value_hints).get_choices(name)

    @property
    def has_cors_options(self) -> bool:
        return self.supports('--cors-origins')

    def get_summary(self) -> str:
        if not self.is_available:
            return (f'Could not detect the supported options of '
                    f'{self.binary_path} ({self.error}). Only options that '
                    f'existed in all llama.cpp versions are used.')
        return f'Detected {len(self.options)} supported options.'


def split_option_line(line: str) -> str:
    """
    Get the option list out of one line of the `--help` output.

    llama.cpp separates the option list from its description with a run of
    spaces, unless the option list is too long; in that case the description
    starts on the next line and the whole line is the option list.
    """
    for match in _SPACE_RUN_PATTERN.finditer(line):
        if match.start() >= _FIRST_ALIAS_COLUMN:
            return line[:match.start()].rstrip()
    return line.rstrip()


def parse_help_output(help_output: str) -> HelpOptions:
    """
    Parse the option list out of the `--help` output of a llama.cpp binary.

    Options that llama.cpp marks as removed are ignored: their help text is
    still printed, but passing them aborts the program. This matters for
    options that were renamed, for example `--draft-max`, which was replaced by
    `--spec-draft-n-max`.
    """
    parsed = HelpOptions()
    option_entries: list[tuple[str, list[str]]] = []
    for line in help_output.splitlines():
        if _OPTION_LINE_PATTERN.match(line):
            option_part = split_option_line(line)
            # The rest of the line is the first line of the description.
            description = line[len(option_part):].strip()
            option_entries.append((option_part, [description] if description
                                   else []))
        elif option_entries and line.startswith(' '):
            # The description of an option is wrapped onto continuation lines
            # that are indented.
            option_entries[-1][1].append(line.strip())
    for option_part, description_lines in option_entries:
        description = ' '.join(description_lines).lower()
        if 'has been removed' in description:
            continue
        matches = list(_OPTION_NAME_PATTERN.finditer(option_part))
        if not matches:
            continue
        # Anything after the last option name is the value hint, for example
        # `N`, `[on|off]` or `{greedy,probabilistic}`.
        value_hint = (option_part[matches[-1].end():].strip()
                      .lstrip(',').strip())
        for match in matches:
            option_name = match.group(0)
            parsed.options[option_name] = bool(value_hint)
            parsed.value_hints[option_name] = value_hint
    return parsed


def _run_probe(binary_path: str) -> tuple[str, str | None]:
    """Run `llama-server --help` and return its output and an error message."""
    environment = dict(os.environ)
    # The help output must not be affected by a user's default arguments.
    for variable in list(environment):
        if variable.startswith('LLAMA_ARG_'):
            del environment[variable]
    try:
        result = subprocess.run(
            [binary_path, '--help'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors='replace', timeout=PROBE_TIMEOUT_SECONDS,
            env=environment, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return '', str(error)
    return result.stdout or '', None


# The capabilities are cached per binary path so that probing only happens once
# per application run.
_capabilities_cache: dict[tuple[str, int, int], ServerCapabilities] = {}


def get_server_capabilities(binary_path: str) -> ServerCapabilities:
    """
    Get the options supported by the `llama-server` binary at `binary_path`.
    The result is cached for the lifetime of the process; the cache is
    invalidated when the binary is replaced.
    """
    binary_path = (binary_path or '').strip()
    if not binary_path:
        return ServerCapabilities(binary_path=binary_path, is_available=False,
                                  error='no binary path is set')
    try:
        binary_stat = Path(binary_path).stat()
    except OSError as error:
        return ServerCapabilities(binary_path=binary_path, is_available=False,
                                  error=str(error))
    cache_key = (binary_path, binary_stat.st_mtime_ns, binary_stat.st_size)
    cached = _capabilities_cache.get(cache_key)
    if cached is not None:
        return cached
    help_output, error = _run_probe(binary_path)
    parsed = parse_help_output(help_output)
    # Fewer than a handful of options means that the output was not the
    # expected help text (for example because the binary is a wrapper).
    is_available = error is None and len(parsed.options) >= 20
    capabilities = ServerCapabilities(
        binary_path=binary_path,
        is_available=is_available,
        options=parsed.options,
        value_hints=parsed.value_hints,
        error=error if error is not None else (
            None if is_available else 'the --help output was not recognized'),
        help_output=help_output,
    )
    _capabilities_cache[cache_key] = capabilities
    return capabilities


def clear_capabilities_cache():
    """Clear the cache, for example when the user changes the binary path."""
    _capabilities_cache.clear()
