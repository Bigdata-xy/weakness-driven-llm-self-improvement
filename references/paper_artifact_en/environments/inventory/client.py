"""OpenAI-compatible HTTP client; does not load, start or stop model services."""
import copy
import json
import os
import urllib.request


class HTTPModel:
    def __init__(self, base_url, name, timeout=1200, api_key=None):
        self.base_url = base_url.rstrip('/')
        self.name = name
        self.timeout = timeout
        self.api_key = api_key or os.environ.get('INVENTORY_API_KEY')
        self.calls = []

    def complete(self, messages, sampling, seed):
        payload = dict(model=self.name, messages=copy.deepcopy(messages), seed=seed, **sampling)
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        request = urllib.request.Request(self.base_url+'/v1/chat/completions',
                                        data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        if result['model'] != self.name or len(result['choices']) != 1:
            raise RuntimeError('Unexpected model identity or response count')
        self.calls.append({'request': payload, 'response': result})
        return result['choices'][0]['message']['content'] or ''
