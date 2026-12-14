"""Prompt and parsing functions from the frozen MMLU-Pro collection code."""
import re


def parse_answer(text, L=10):
    # Accept repeated identical final labels and a bare-letter-only response;
    # never guess from prose, conflicting answers, or hidden reasoning.
    clean=text.replace('**','').strip()
    bare=re.fullmatch(r'([A-J])[.)]?',clean,re.I)
    matches = [bare[1]] if bare else re.findall(r'^\s*Answer\s*:\s*([A-J])\s*[.]?\s*$',clean,re.M|re.I)
    choices={m.upper() for m in matches}
    if len(choices) != 1: return -1
    letter = ord(choices.pop()) - ord('A')
    return letter if letter < L else -1


def prompt_for(task):
    return ("Answer the following multiple-choice question. End your reply with a line 'Answer: <letter>'.\n\nQuestion: "
            + task['question'] + '\n' + '\n'.join(f'{chr(65+i)}. {o}' for i,o in enumerate(task['options'])))
