# Copyright (C) 2026 Kyrylo Homberh
# SPDX-License-Identifier: AGPL-3.0-only
"""Stage 4: plain-language explanations of saved backtest results.

facts.py         turns saved engine output into a small list of named facts
writer.py        the instructions for a language model, the template writer and the explain() flow
checker.py       rejects any draft that breaks the rules below
online_model.py  the connection to an online language model (optional, paid per request)
gemini_model.py  the connection to Google's free model (optional)

A writer never types a number. It writes sentences with placeholders such as {avg_r}, and the
engine's own value is filled in afterwards, so a figure cannot be invented or miscopied.
Explanations describe evidence. They never predict and never give trading advice.
"""
