import re


TIME_OF_DAY = re.compile(
    r'(?i)(?:^|(?<=[.!?;\n]))\s*(?:(?:lúc đó|khi đó|thời điểm đó)\s+(?:là|vào)\s+|vào\s+)'
    r'buổi\s+(sáng|trưa|chiều|tối)\s*(?:[.!?;]|$)'
)
HOURS = {'sáng': (6, 10), 'trưa': (11, 13), 'chiều': (14, 17), 'tối': (18, 23)}
QA = re.compile(
    r'(?i)(?:^|(?<=[.!?;])|(?<=\n))\s*(?:hỏi\b[^.!?]*|[^.!?;\n]*\bbao nhiêu\b[^.!?]*)\?\s*$'
)
SCENE_START = (
    r'(?:trên|dưới)\s+(?:mặt |sàn |bàn |đảo |quầy )?[^.!?;]{0,90}?\bcó\b'
    r'|(?:một\s+)?(?:chiếc\s+)?khăn\b[^.!?;]{0,70}?\b(?:vắt|treo)\b'
)
SCENE = re.compile(r'(?i)^(?:' + SCENE_START + r')')
CAPTION_SUBJECT = re.compile(
    r'(?i)^(?:(?:ở|trong|ngay|sát|phía|bên|cạnh|trước|sau|gần)\s+[^.!?;]*?,\s+)*?'
    r'(?:một\s+)?(người\s+(?:mặc|đàn|phụ nữ|khác|thứ|đội|đeo|tóc|có râu)\b)'
)
SINGLE_KITCHEN = re.compile(
    r'(?i)(?:không có ai khác|ngoài (?:cô|anh|người) ấy ra không có ai khác)\s+trong bếp'
)
EMPTY_KITCHEN = re.compile(
    r'(?i)^(?:ngoài (?:cô|anh|người) ấy ra\s+)?không có ai khác trong bếp[^.!?;]*'
)
CLAUSE = re.compile(
    r'(?:[.!?;:]\s+|\n+|,\s+(?:còn|trong khi)\s+)'
    r'(?=(?:' + SCENE_START + r')|'
    r'(?:(?:cùng lúc|đồng thời|trong khi)\s*,?\s+)?'
    r'(?:(?:ở|trong|ngay|sát|phía|bên|cạnh|trước|sau|gần)\s+[^,.!?;]{1,100}?(?:,\s*|\s+))?'
    r'(?:có\s+)?(?:một\s+|hai\s+)?người\s+(?!đó\b|này\b|ấy\b|kia\b))',
    re.IGNORECASE,
)


def search_description(text):
    description = QA.sub('', text.strip()).strip()
    description = TIME_OF_DAY.sub('', description).strip()
    if not SINGLE_KITCHEN.search(description):
        return description
    return ' '.join(sentence for sentence in re.split(r'(?<=[.!?;])\s+|\n+', description)
                    if not EMPTY_KITCHEN.match(sentence))


def scene_parts(text, hints):
    parts = [part.strip() for description in (text, *hints)
             for part in CLAUSE.split(search_description(description)) if part.strip()]
    return list(dict.fromkeys(parts))[:9]
