"""Trusted model registry.

Expected sha256 values come from the checked-in registry file. They are compared with
hashes of the files on disk, and each code file must be the file of the module the
service actually imports. Any mismatch, missing file or missing loader makes that model
unavailable; there is no fallback. Nothing is trained or fitted here.
"""
import hashlib
import importlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REGISTRY = Path(__file__).resolve().parent/'registry.json'
PROFILES = ('default', 'research')
ROLES = ('classifier', 'grouper', 'forecaster')
# kinds this service can serve; anything else (e.g. behavior-lgbm) has no loader.
LOADABLE = {'rule-identify', 'template', 'rate90'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registry:
    def __init__(self, path=None, profile='default', code_root=None):
        if profile not in PROFILES:
            raise ValueError('unknown profile')
        self.profile = profile
        self.root = Path(code_root or PROJECT_ROOT).resolve()
        doc = json.loads(Path(path or DEFAULT_REGISTRY).read_text(encoding='utf-8'))
        self.meta = {k: doc[k] for k in ('service_version', 'contract_version', 'taxonomy_version')}
        self.entries = [m for m in doc['models'] if profile in m.get('profiles', ())]
        self.status = {m['id']: self._check(m) for m in self.entries}

    def _check(self, m):
        """Return None if the model can be served, else a reason code."""
        art = m.get('artifact')
        if art is not None:
            p = self.root/art['path']
            if not p.is_file():
                return 'artifact_missing'
            if sha256(p) != art['sha256']:
                return 'hash_mismatch'
        if m.get('kind') not in LOADABLE:
            return 'no_loader'
        for f in m['code']:
            p = (self.root/f['path']).resolve()
            if not p.is_file():
                return 'code_missing'
            if sha256(p) != f['sha256']:
                return 'hash_mismatch'
            try:
                mod = importlib.import_module(f['module'])
            except Exception:
                return 'load_failed'
            if Path(mod.__file__).resolve() != p:
                return 'module_mismatch'
        return None

    def for_role(self, role):
        return [m for m in self.entries if m['role'] == role]

    def resolve(self, role, requested):
        """Return (entry, None) or (None, http_status). 409 unknown, 503 unavailable."""
        candidates = self.for_role(role)
        if requested is None:
            entry = next((m for m in candidates if m.get('default')), None)
            if entry is None:
                return None, 503
        else:
            entry = next((m for m in candidates if m['id'] == requested), None)
            if entry is None:
                return None, 409
        return (entry, None) if self.status[entry['id']] is None else (None, 503)

    def listing(self):
        out = []
        for m in self.entries:
            item = {k: v for k, v in m.items() if k not in ('code', 'artifact', 'profiles', 'kind')}
            item['availability'] = 'available' if self.status[m['id']] is None else 'unavailable'
            item['code'] = [{'path': f['path'], 'sha256': f['sha256']} for f in m['code']]
            item['artifact'] = None if m.get('artifact') is None else dict(m['artifact'])
            out.append(item)
        return out

    def health(self):
        models = [{'id': m['id'], 'role': m['role'],
                   'status': 'available' if self.status[m['id']] is None else 'unavailable',
                   'reason': self.status[m['id']]} for m in self.entries]
        return {'status': 'ok' if all(x['status'] == 'available' for x in models) else 'degraded',
                'profile': self.profile, **self.meta, 'models': models}
