"""Plan image searches via an authenticated planner CLI with a validated tool boundary."""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

from pydantic import BaseModel, Field, ValidationError

MODEL = 'gpt-6-luna'


class AgentUnavailable(RuntimeError): pass


class AgentInput(BaseModel):
    instruction: str = Field(min_length=1, max_length=4000)
    current: dict = Field(default_factory=dict)
    history: list[str] = Field(default_factory=list, max_length=6)


SYSTEM = """Plan one search over CURRENT. Return only changed fields in edits; empty edits if unclear.
For a new scene, replace text and clear hints. For an additional hint, append a concise paraphrase to hints, retaining earlier hints. For an explicit correction, update the field or hint it corrects. Keep all hints tied to the same target image.
Paraphrase people separately: keep garment, color, action, held item and location bound to the same person. Preserve exact counts, negation, spatial direction and uncertainty. Do not invent an hour, zone, identity or answer. For QA, search by its visual evidence, never guess the answer. Ask for a visual hint when there is none.
Choose search_mode only if explicitly requested, so the selected mode otherwise remains unchanged.
CURRENT is authoritative: preserve unrelated filters. New scene replaces text/conflicting objects; follow-ups edit only requested conditions. Semantic text concise English; filter-only requests need no semantic text.
Allowed labels/colors/days/sources are in schema. Never invent. Bare N people means exactly N (min=max); at least N min=N,max=null; at most N min=0,max=N; more/less than are strict. All object constraints AND; default count_source=detected. Metadata only when explicit, cannot count colors, missing counts unknown. Red shirt means shirt/red, not person/red. Preserve existing color thresholds (host handles).
Hours inclusive 0..23. Frame is not seconds. Event order/identity/spatial relations stay semantic with short Vietnamese warning, never enforced filters. Unsupported labels stay semantic with warning. Ambiguous: ask short Vietnamese question in clarification, edits=[]; otherwise clarification="". No tools/files. No prose beyond JSON."""


def output_schema(context):
    nullable = lambda values: {'anyOf':[{'type':'string','enum':values},{'type':'null'}]}
    obj = {'type':'object','additionalProperties':False,'properties':{
        'label':{'type':'string','enum':context['labels']},
        'color':nullable(context['colors']),
        'min_count':{'type':'integer','minimum':0,'maximum':100},
        'max_count':{'anyOf':[{'type':'integer','minimum':0,'maximum':100},{'type':'null'}]},
        'count_source':{'type':'string','enum':['detected','metadata']},
    },'required':['label','color','min_count','max_count','count_source']}
    edit = {'type':'object','additionalProperties':False,'properties':{
        'field':{'type':'string','enum':['text','day','source','hour_from','hour_to','objects','hints','search_mode']},
        'value':{'anyOf':[{'type':'string','maxLength':600},{'type':'integer','minimum':0,'maximum':23},
            {'type':'null'},{'type':'array','items':obj,'maxItems':12},
            {'type':'array','items':{'type':'string','maxLength':600},'maxItems':8}]},
    },'required':['field','value']}
    return {'type':'object','additionalProperties':False,'properties':{
        'edits':{'type':'array','items':edit,'maxItems':8},
        'clarification':{'type':'string','maxLength':200},
        'warnings':{'type':'array','items':{'type':'string','maxLength':200},'maxItems':3},
    },'required':['edits','clarification','warnings']}


OBJECT_ALIASES = {
    'nguoi': 'person', 'people': 'person', 'ao': 'shirt', 'ao so mi': 'shirt',
    'ao khoac': 'jacket', 'quan': 'pants', 'tap de': 'apron',
    'coc': 'cup', 'ly': 'cup', 'chai': 'bottle', 'bat': 'bowl', 'chen': 'bowl',
    'dia': 'plate', 'thia': 'spoon', 'muong': 'spoon', 'nia': 'fork',
    'dao': 'knife', 'noi': 'pot', 'chao': 'pan', 'am dun': 'kettle',
    'bon rua': 'sink', 'voi nuoc': 'faucet', 'tu lanh': 'refrigerator',
    'lo vi song': 'microwave', 'lo nuong': 'oven', 'bep': 'stove', 'thot': 'cutting board',
}
COLOR_ALIASES = {
    'den': 'black', 'trang': 'white', 'xam': 'gray', 'do': 'red', 'cam': 'orange',
    'vang': 'yellow', 'xanh la': 'green', 'xanh cyan': 'cyan', 'xanh duong': 'blue',
    'tim': 'purple', 'hong': 'pink', 'nau': 'brown',
}
COUNT = r'dung|chinh xac|it nhat|toi thieu|toi da|nhieu nhat|hon|duoi|it hon'
HOUR = r'(\d{1,2})(?: ?(?:h|gio))'


def normalized(text):
    plain = ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                    if unicodedata.category(c) != 'Mn').replace('đ', 'd')
    return ' '.join(plain.strip().rstrip('.!').split())


def local_edit(instruction, current, context):
    """Consume complete clauses only, preserving unrelated search state."""
    query = current.model_dump()
    labels = {normalized(label): label for label in context['labels']}
    labels.update({alias: name for alias, name in OBJECT_ALIASES.items() if name in context['labels']})
    colors = {normalized(color): color for color in context['colors']}
    colors.update({alias: name for alias, name in COLOR_ALIASES.items() if name in context['colors']})
    days = {normalized(day): day for day in context.get('days', [])}
    changed = set()
    for clause in re.split(r'\s*[,;\n]\s*', instruction.strip()):
        text = normalized(clause)
        if re.fullmatch(r'(?:bo|xoa) (?:loc )?mau', text):
            for obj in query['objects']:
                obj['color'] = None
            continue
        if re.fullmatch(r'(?:bo|xoa) (?:loc )?(?:gio|thoi gian)', text):
            query.update(hour_from=None, hour_to=None)
            continue
        if re.fullmatch(r'(?:bo|xoa) (?:loc )?ngay', text):
            query['day'] = None
            continue
        day = re.fullmatch(r'(?:(?:ngay|day) ?)(\d+)', text)
        if day:
            key = 'day' + day[1]
            value = days.get(key) or days.get('day ' + day[1]) or days.get('ngay ' + day[1])
            if value is None or 'day' in changed:
                return None
            query['day'] = value
            changed.add('day')
            continue
        hours = re.fullmatch(r'(?:tu )?' + HOUR + r' ?(?:den|[-–]) ?' + HOUR, text)
        single = re.fullmatch(r'(?:luc )?' + HOUR, text)
        if hours or single:
            start = int((hours or single)[1])
            end = int(hours[2]) if hours else start
            if not 0 <= start <= end <= 23 or 'hour' in changed:
                return None
            query.update(hour_from=start, hour_to=end)
            changed.add('hour')
            continue

        match = re.fullmatch(
            rf'(?:(them|doi thanh|chi|tim|loc|co|khong co) )?(?:({COUNT}) )?(?:(\d{{1,3}}) )?(.+)', text)
        if not match:
            return None
        action, mode, number, phrase = match.groups()
        label, color = labels.get(phrase), None
        if label is None:
            for alias in sorted(colors, key=len, reverse=True):
                suffix = ' ' + alias
                if phrase.endswith(suffix) and phrase[:-len(suffix)] in labels:
                    label, color = labels[phrase[:-len(suffix)]], colors[alias]
                    break
        if label is None or (mode and number is None) or (action == 'khong co' and number is not None):
            return None
        minimum, maximum = (int(number), int(number)) if number else (1, None)
        if action == 'khong co':
            minimum, maximum = 0, 0
        elif mode in ('it nhat', 'toi thieu'):
            maximum = None
        elif mode in ('toi da', 'nhieu nhat'):
            minimum = 0
        elif mode == 'hon':
            minimum, maximum = minimum + 1, None
        elif mode in ('duoi', 'it hon'):
            minimum, maximum = 0, maximum - 1
        key = (label, color)
        if key in changed or minimum > 100 or (maximum is not None and not minimum <= maximum <= 100):
            return None
        changed.add(key)
        previous = next((f for f in query['objects'] if (f['label'], f['color']) == key
                         and f['count_source'] == 'detected'), None)
        obj = {**(previous or {}), 'label': label, 'color': color, 'min_count': minimum,
               'max_count': maximum, 'count_source': 'detected'}
        query['objects'] = [f for f in query['objects'] if f is not previous] + [obj]

    query['offset'] = 0
    return query, 'Đã cập nhật bộ lọc.'


class QueryAgent:
    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None: cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.provider = os.environ.get('QUERY_AGENT_PROVIDER', '').strip().lower() or 'codex'
        if self.provider == 'claude':
            self.model = os.environ.get('CLAUDE_QUERY_MODEL', '').strip() or 'haiku'
        else:
            self.model = os.environ.get('CODEX_QUERY_MODEL', '').strip() or MODEL
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.executable = (
            os.environ.get(f'{self.provider.upper()}_QUERY_EXECUTABLE') or shutil.which(self.provider)
            if self.provider in ('codex', 'claude') else None
        )

    def parse(self, request, context):
        from search_api import SearchRequest
        started = time.monotonic()
        current = SearchRequest.model_validate(request.current)
        local = local_edit(request.instruction,current,context)
        if local:
            query, message = local
            try:
                query = SearchRequest.model_validate(query)
            except ValidationError:
                local = None
        if local:
            return {'model':self.model,'engine':'local','message':message,'warnings':[],
                'needs_clarification':False,'plan':{'state':'ready','tool':'search_images'},'query':query.model_dump(),'elapsedMs':round((time.monotonic()-started)*1000),
                'usage':{'input_tokens':0,'output_tokens':0}}
        key=json.dumps([request.instruction,current.model_dump(),context],sort_keys=True,ensure_ascii=False)
        cached=self.cache.get(key)
        if cached:
            reply=deepcopy(cached)
            reply.update(engine='cache',elapsedMs=round((time.monotonic()-started)*1000),usage={'input_tokens':0,'output_tokens':0})
            return reply
        if self.provider not in ('codex', 'claude'):
            raise AgentUnavailable('QUERY_AGENT_PROVIDER phải là codex hoặc claude.')
        if not self.executable:
            raise AgentUnavailable(f'Không tìm thấy CLI cho {self.provider}. Kiểm tra cài đặt và PATH.')
        fields = ['text','day','source','hour_from','hour_to','objects','hints','search_mode']
        clean_current = {k:v for k,v in current.model_dump().items() if k in fields and v not in (None,'',[])}
        for obj in clean_current.get('objects',[]): obj.pop('min_color_fraction',None)
        # Current structured state replaces conversation history; avoid replaying prose.
        prompt = json.dumps({'instruction':request.instruction,'current':clean_current,'days':context['days'],'sources':context['sources']},ensure_ascii=False,separators=(',',':'))
        if not self.lock.acquire(blocking=False):
            raise AgentUnavailable('Agent đang xử lý một yêu cầu. Thử lại sau vài giây.')
        started = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix='image-query-agent-') as temporary:
                root = Path(temporary)
                schema = root/'schema.json'
                output = root/'response.json'
                schema_json = json.dumps(output_schema(context), ensure_ascii=False, separators=(',', ':'))
                schema.write_text(schema_json, encoding='utf-8')
                instructions=root/'instructions.txt'
                instructions.write_text(SYSTEM,encoding='utf-8')
                if self.provider == 'claude':
                    command = [self.executable, '--print', '--model', self.model,
                               '--output-format', 'json', '--json-schema', schema_json,
                               '--system-prompt-file', str(instructions), '--max-turns', '1',
                               '--safe-mode', '--no-session-persistence', '--tools', '',
                               '--strict-mcp-config', '--disallowedTools', 'mcp__*']
                else:
                    command = [self.executable,'exec','--ignore-user-config','--ephemeral',
                        '--skip-git-repo-check','--sandbox','read-only','--model',self.model,
                        '-c','model_reasoning_effort="low"','-c','approval_policy="never"',
                        '-c','project_doc_max_bytes=0','-c','model_instructions_file='+json.dumps(str(instructions)),
                        '-c','model_verbosity="low"','-c','model_reasoning_summary="none"',
                        '-c','skills.max_context_tokens=1','--enable','skip_host_skill_discovery',
                        '--disable','shell_tool','--disable','apps',
                        '--disable','browser_use','--disable','computer_use','--disable','view_image',
                        '--color','never','--json','--output-schema',str(schema),'-o',str(output),'-']
                    for feature in ('multi_agent','plugins','skill_search','code_mode_host','unified_exec',
                                    'sleep_tool','image_generation','goals','workspace_dependencies'):
                        command.extend(['--disable',feature])
                # No Kaggle token, GPU key, API keys or project secrets are inherited.
                allowed_env = {'SYSTEMROOT','SYSTEMDRIVE','COMSPEC','PATH','PATHEXT','TEMP','TMP',
                               'USERPROFILE','APPDATA','LOCALAPPDATA','HOMEDRIVE','HOMEPATH','CODEX_HOME',
                               'HTTP_PROXY','HTTPS_PROXY','NO_PROXY','SSL_CERT_FILE'}
                env = {k:v for k,v in os.environ.items() if k.upper() in allowed_env}
                result = subprocess.run(command,input=prompt,capture_output=True,text=True,encoding='utf-8',
                    errors='replace',cwd=root,env=env,timeout=60,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                if result.returncode or (self.provider == 'codex' and not output.exists()):
                    # Keep diagnostic details local; never send CLI internals/auth to the browser.
                    diagnostic = Path(__file__).parent/'.work'/'query_agent_error.log'
                    diagnostic.parent.mkdir(exist_ok=True)
                    diagnostic.write_text(result.stderr[-10000:]+'\n'+result.stdout[-10000:],encoding='utf-8')
                    raise AgentUnavailable(f'{self.provider} chưa trả kết quả. Kiểm tra đăng nhập/model và thử lại.')
                usage = {}
                if self.provider == 'claude':
                    envelope = json.loads(result.stdout)
                    if not isinstance(envelope, dict) or envelope.get('type') != 'result' or envelope.get('subtype') != 'success' or envelope.get('is_error'):
                        raise AgentUnavailable('Claude chưa trả kế hoạch. Kiểm tra đăng nhập và model.')
                    answer = envelope['structured_output']
                    usage = envelope.get('usage') or {}
                else:
                    answer = json.loads(output.read_text(encoding='utf-8'))
                    for line in result.stdout.splitlines():
                        try: event = json.loads(line)
                        except ValueError: continue
                        if isinstance(event, dict) and event.get('type') == 'turn.completed':
                            usage = event.get('usage', {})
                edits={}
                for edit in answer['edits']:
                    field=edit['field']
                    if field not in fields or field in edits: raise ValueError('Invalid/duplicate edit')
                    value=edit['value']
                    if field=='text' and not isinstance(value,str): raise ValueError('Invalid text')
                    if field in ('day','source') and value is not None and not isinstance(value,str): raise ValueError('Invalid facet')
                    if field in ('hour_from','hour_to') and value is not None and type(value) is not int: raise ValueError('Invalid hour')
                    if field=='objects' and not isinstance(value,list): raise ValueError('Invalid objects')
                    if field=='hints' and (not isinstance(value,list) or any(not isinstance(hint,str) or len(hint)>600 for hint in value)):
                        raise ValueError('Invalid hints')
                    if field=='search_mode' and value not in ('fast','2b','ensemble','caption','hybrid'):
                        raise ValueError('Invalid search mode')
                    edits[field]=value
                for proposed in edits.get('objects',[]):
                    previous = next((f for f in current.objects if f.label == proposed['label'] and f.color == proposed.get('color') and f.count_source == proposed['count_source']), None)
                    proposed['min_color_fraction'] = previous.min_color_fraction if previous else .15
                query = SearchRequest.model_validate({**current.model_dump(), **edits, 'offset':0})
                if query.search_mode == 'caption' and (query.query_asset or query.reference_id or query.positive_ids or query.negative_ids):
                    raise ValueError('Caption requires a text-only query')
                for f in query.objects:
                    if f.label not in context['labels'] or f.color and f.color not in context['colors']:
                        raise ValueError('Unknown object/color')
                if query.day and query.day not in context['days'] or query.source and query.source not in context['sources']:
                    raise ValueError('Unknown day/source')
                clarification=str(answer['clarification'])[:200]
                names={'text':'nội dung','day':'ngày','source':'nguồn','hour_from':'giờ bắt đầu','hour_to':'giờ kết thúc','objects':'object/màu/số lượng','hints':'hint','search_mode':'chế độ tìm'}
                message=clarification or ('Đã chỉnh '+', '.join(names[k] for k in edits)+'.' if edits else 'Giữ nguyên điều kiện.')
                reply={'model':self.model,'engine':self.provider,'message':message,
                       'warnings':[str(x)[:200] for x in answer['warnings'][:3]],
                       'needs_clarification':bool(clarification),
                       'plan':{'state':'clarify' if clarification else 'ready',
                               'tool':None if clarification else 'search_images'},
                       'query':current.model_dump() if clarification else query.model_dump(),
                       'elapsedMs':round((time.monotonic()-started)*1000),'usage':usage}
                self.cache[key]=deepcopy(reply)
                if len(self.cache)>128: self.cache.popitem(last=False)
                return reply
        except OSError as exc:
            raise AgentUnavailable(f'Không chạy được CLI cho {self.provider}. Kiểm tra đường dẫn và quyền truy cập.') from exc
        except subprocess.TimeoutExpired as exc:
            raise AgentUnavailable(f'{self.provider} phản hồi quá thời gian. Điều kiện hiện tại được giữ nguyên; có thể thử lại.') from exc
        except (ValueError,KeyError,TypeError) as exc:
            raise AgentUnavailable('Agent trả điều kiện không hợp lệ. Điều kiện hiện tại được giữ nguyên.') from exc
        finally:
            self.lock.release()
