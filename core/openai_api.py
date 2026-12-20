"""Synchronous GPT-6 Luna transport and usage accounting."""
import os
from pathlib import Path
from time import perf_counter

import requests

MODEL = 'gpt-6-luna'
URL = 'https://api.openai.com/v1/responses'


def read_api_key(dotenv_path=Path(__file__).resolve().parents[1] / '.env'):
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if key:
        return key
    try:
        with dotenv_path.open(encoding='utf-8-sig') as lines:
            for line in lines:
                name, separator, value = line.partition('=')
                if separator and name.strip() == 'OPENAI_API_KEY':
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                        value = value[1:-1].strip()
                    return value
    except FileNotFoundError:
        pass
    return ''


def respond(prompt, response_format, think, max_tokens, api_key, calls):
    payload = {'model': MODEL, 'input': prompt, 'max_output_tokens': max_tokens,
               'reasoning': {'effort': 'low' if think else 'none'}, 'store': False}
    if response_format == 'json':
        payload['text'] = {'format': {'type': 'json_object'}}
    elif response_format is not None:
        raise ValueError('Unsupported OpenAI response format')
    call = {'status': 'request_failed', 'usage': None}
    calls.append(call)
    start = perf_counter()
    try:
        response = requests.post(URL, json=payload, timeout=180, allow_redirects=False,
                                 headers={'Authorization': 'Bearer ' + api_key})
    finally:
        call['seconds'] = round(perf_counter() - start, 6)
    if not 200 <= response.status_code < 300:
        call['http_status'] = response.status_code
        raise RuntimeError(f'OpenAI Responses API returned HTTP {response.status_code}')
    data = response.json()
    call.update(status=data.get('status'), usage=data.get('usage'))
    if data.get('status') != 'completed':
        raise RuntimeError(f"OpenAI response did not complete: {data.get('status')}")
    text = ''.join(part['text'] for item in data.get('output', []) if item['type'] == 'message'
                   for part in item['content'] if part['type'] == 'output_text')
    if not text.strip():
        call['status'] = 'no_output_text'
        raise RuntimeError('OpenAI response contained no output text')
    return text


def summarize(calls, elapsed):
    input_tokens = cached_tokens = output_tokens = cost = 0
    for call in calls:
        usage = call['usage']
        if usage is None:
            continue
        inp, out = usage['input_tokens'], usage['output_tokens']
        cached = (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
        input_tokens += inp
        cached_tokens += cached
        output_tokens += out
        input_factor, output_factor = (2, 1.5) if inp > 272_000 else (1, 1)
        cost += (input_factor * (0.10 * (inp - cached) + 0.01 * cached) + output_factor * 0.50 * out) / 1_000_000
    return {'provider': 'openai', 'model': MODEL, 'elapsed_seconds': round(elapsed, 6),
            'api_seconds': round(sum(call['seconds'] for call in calls), 6),
            'request_count': len(calls), 'requests_without_usage': sum(c['usage'] is None for c in calls),
            'input_tokens': input_tokens, 'cached_input_tokens': cached_tokens, 'output_tokens': output_tokens,
            'estimated_usd': round(cost, 9), 'calls': calls}
