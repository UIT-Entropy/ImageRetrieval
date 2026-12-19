import { useEffect, useRef, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import * as Dialog from '@radix-ui/react-dialog'
import { ArrowLeft, ArrowRight, ChevronDown, ChevronUp, Download, ImagePlus, Search, Sparkles, Star, ThumbsUp, ThumbsDown, Send, Grid3X3, Trash2, X } from 'lucide-react'
import { imageApi, type DetectedObject, type EmbeddingModel, type ImageHit, type ImageObjectFilter, type ImageResults, type ImageSearchRequest, type DRESSession } from '../api/imageSearch'
import { Button, Spinner } from '../components/ui'
import { RetryImage } from '../components/RetryImage'
import { DRESAccess } from './DRESAccess'
import './imageSearch.css'

const embeddingLabels: Record<EmbeddingModel, string> = {
  siglip2: 'SigLIP2', eva: 'EVA-CLIP', dfn: 'DFN5B-CLIP', qwen2b: 'Qwen 2B', qwen8b: 'Qwen 8B',
}
const defaultEnsemble: EmbeddingModel[] = ['siglip2', 'eva', 'dfn']
const emptyQuery: ImageSearchRequest = { text: '', objects: [], offset: 0, limit: 20, rerank_k: 3 }
const shortlistKey = 'image-retrieval-shortlist-v1'
const historyKey = 'image-retrieval-history-v1'
const questionHistoryKey = 'image-retrieval-questions-v1'
type QuestionSearch = ImageSearchRequest & {
  historyId?: string
  rankings?: Record<number, ImageResults>
}
type QuestionHistory = {
  active: string
  questions: { name: string; searches: QuestionSearch[] }[]
}
function searchRequest(entry: QuestionSearch): ImageSearchRequest {
  const { historyId, rankings, ...request } = entry
  return request
}
function saved<T>(key: string, fallback: T): T {
  try { return JSON.parse(localStorage.getItem(key) ?? 'null') as T ?? fallback } catch { return fallback }
}
const hour = (h: number) => `${String(h).padStart(2, '0')}h`
// Accepts a full ID, or just "hour_frame" when the data has a single day and source.
function resolveImageId(value: string, days: string[] = [], sources: string[] = []) {
  const text = value.trim().replace(/\.(jpe?g|png|webp)$/i, '')
  const short = /^(\d{1,2})[\s_:-]+(\d+)$/.exec(text)
  if (short && days.length === 1 && sources.length === 1)
    return `${days[0]}_${sources[0]}_${short[1].padStart(2, '0')}_${short[2]}`
  const full = /^([a-z0-9]+)_([a-z0-9]+)_(\d{1,2})_(\d+)$/i.exec(text)
  if (!full) return text
  const known = (list: string[], part: string) => list.find(item => item.toLowerCase() === part.toLowerCase()) ?? part
  return `${known(days, full[1])}_${known(sources, full[2])}_${full[3].padStart(2, '0')}_${full[4]}`
}
const countOperator = (f: ImageObjectFilter) => f.max_count == null ? 'gte' : f.min_count === f.max_count ? 'eq' : f.min_count === 0 ? 'lte' : 'range'

export function ImageSearchPage() {
  useEffect(() => {
    document.documentElement.classList.add('image-monochrome')
    return () => document.documentElement.classList.remove('image-monochrome')
  }, [])
  return <DRESAccess>{(session, account) => <ImageSearchWorkbench session={session} onAccount={account} />}</DRESAccess>
}

function ImageSearchWorkbench({ session, onAccount }: { session: DRESSession; onAccount: () => void }) {
  const health = useQuery({ queryKey: ['image-health'], queryFn: imageApi.health, retry: 1, refetchInterval: 30_000 })
  const facets = useQuery({ queryKey: ['image-facets'], queryFn: imageApi.facets, retry: 1 })
  const [questionHistory, setQuestionHistory] = useState(() =>
    saved<QuestionHistory>(questionHistoryKey, { active: '', questions: [] }))
  const activeQuestion = questionHistory.questions.find(question => question.name === questionHistory.active)
  const latestSearch = activeQuestion?.searches[0]
  const [draft, setDraft] = useState(() => searchRequest(latestSearch ?? emptyQuery))
  const [query, setQuery] = useState(() => searchRequest(latestSearch ?? emptyQuery))
  const [historyId, setHistoryId] = useState(latestSearch?.historyId)
  const [replaying, setReplaying] = useState(!!latestSearch?.rankings)
  const [historyStorageError, setHistoryStorageError] = useState(false)
  const savedSearch = activeQuestion?.searches.find(entry => historyId && entry.historyId === historyId)
  const savedRanking = replaying ? savedSearch?.rankings?.[query.offset] : undefined
  const [searchElapsedMs, setSearchElapsedMs] = useState<number | null>(null)
  const results = useQuery({ queryKey: ['image-results', query, historyId, replaying], queryFn: async () => {
    if (savedRanking) return savedRanking
    const started = performance.now()
    try {
      const ranking = await imageApi.search(query)
      if (historyId && activeQuestion) {
        setQuestionHistory(state => ({
          ...state,
          questions: state.questions.map(question => question.name === activeQuestion.name
            ? { ...question, searches: question.searches.map(entry =>
                entry.historyId === historyId && !entry.rankings?.[query.offset]
                  ? { ...entry, rankings: { ...entry.rankings, [query.offset]: ranking } }
                  : entry) }
            : question),
        }))
      }
      return ranking
    } finally { setSearchElapsedMs(performance.now() - started) }
  }, initialData: savedRanking, placeholderData: (previous, previousQuery) =>
    previousQuery?.queryKey[2] === historyId && previousQuery?.queryKey[3] === replaying ? previous : undefined,
    retry: false, staleTime: savedRanking ? Infinity : 0, refetchOnWindowFocus: false })
  const [columns, setColumns] = useState(5)
  const [fit, setFit] = useState<'cover' | 'contain'>('contain')
  const [shortlist, setShortlist] = useState<string[]>(() => saved(shortlistKey, []))
  const [history, setHistory] = useState<QuestionSearch[]>(() => saved(historyKey, []))
  const [historyOpen, setHistoryOpen] = useState(false)
  const [questionName, setQuestionName] = useState('')
  const existingQuestion = questionHistory.questions.find(question =>
    question.name.toLowerCase() === questionName.trim().toLowerCase())
  const [onlySaved, setOnlySaved] = useState(false)
  // Searches left behind by "Tìm tương tự", so they can be brought back.
  const [backStack, setBackStack] = useState<{ draft: ImageSearchRequest; query: ImageSearchRequest; historyId?: string; replaying: boolean; onlySaved: boolean }[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [rankAnchor, setRankAnchor] = useState<string | null>(null)
  const openResult = (id: string) => { setRankAnchor(id); setSelected(id) }
  const [active, setActive] = useState(0)
  const [idText, setIdText] = useState('')
  const findById = useMutation({ mutationFn: imageApi.detail,
    // Opens the viewer only: the query form and the current ranking stay as they are.
    onSuccess: hit => openResult(hit.imageID) })
  const submitId = () => {
    const id = resolveImageId(idText, facets.data?.days, facets.data?.sources)
    if (id && !findById.isPending) findById.mutate(id)
  }
  const [submitMessage, setSubmitMessage] = useState('')
  const submitting = useRef(false)
  const quickSubmit = useMutation({ mutationFn: imageApi.dresSubmit, retry: false, onSettled: () => { submitting.current = false }, onSuccess: result => setSubmitMessage(`${result.submission ?? 'Đã gửi'}${result.description ? ` · ${result.description}` : ''}`), onError: error => setSubmitMessage(error.message) })
  const [frameOpen, setFrameOpen] = useState(false)
  const [quickFrame, setQuickFrame] = useState('')
  const [qaOpen, setQaOpen] = useState(false)
  const [qaText, setQaText] = useState('')
  const qaSubmit = useMutation({ mutationFn: (text: string) => imageApi.dresSubmit({ text }), retry: false,
    onSuccess: result => { setSubmitMessage(`QA · ${result.submission ?? 'Đã gửi'}${result.description ? ` · ${result.description}` : ''}`); setQaOpen(false); setQaText('') } })
  const [preview, setPreview] = useState<string | null>(null)
  const [uploadError, setUploadError] = useState('')
  const [agentInstruction, setAgentInstruction] = useState('')
  const [agentHistory, setAgentHistory] = useState<string[]>([])
  const [panel, setPanel] = useState<'search' | 'agent' | null>('search')
  const [messages, setMessages] = useState<{ role: 'user' | 'assistant'; text: string; warnings?: string[] }[]>([])
  const chatEnd = useRef<HTMLDivElement>(null)
  const chatInput = useRef<HTMLTextAreaElement>(null)
  const composerRef = useRef<HTMLElement>(null)
  const draftRef = useRef(draft)
  useEffect(() => { draftRef.current = draft }, [draft])
  const agent = useMutation({ mutationFn: ({ instruction, current, history }: { instruction: string; current: ImageSearchRequest; history: string[] }) => imageApi.parse(instruction, current, history) })
  useEffect(() => { chatEnd.current?.scrollIntoView({ block: 'nearest' }) }, [messages, agent.isPending, panel])
  useEffect(() => { if (panel === 'agent') chatInput.current?.focus(); if (panel === 'search') composerRef.current?.querySelector('textarea')?.focus() }, [panel])
  const fileInput = useRef<HTMLInputElement>(null)
  const resultsRef = useRef<HTMLElement>(null)
  const multiModel = health.data?.multiModel
  const availableModels = health.data?.availableModels ?? Object.keys(embeddingLabels) as EmbeddingModel[]
  const temporalMode = draft.search_mode === 'temporal'
  const temporalEvents = draft.temporal_events ?? ['', '']
  const temporalTarget = draft.temporal_target ?? 1
  const captionMode = draft.search_mode === 'caption' || temporalMode
  const singleFrameMode = useRef<ImageSearchRequest['search_mode']>(undefined)
  const setTemporal = (enabled: boolean) => {
    if (enabled === temporalMode) return
    if (enabled) singleFrameMode.current = draft.search_mode
    setDraft(d => enabled
      ? { ...d, search_mode: 'temporal', reference_id: undefined, query_asset: undefined,
          positive_ids: [], negative_ids: [], rerank: false, rerank_model: 'off',
          temporal_events: d.temporal_events ?? ['', d.text], temporal_target: d.temporal_target ?? 1 }
      : { ...d, search_mode: singleFrameMode.current })
  }
  const moveTemporalStep = (from: number, to: number) => {
    const steps = [...temporalEvents]
    const [step] = steps.splice(from, 1)
    steps.splice(to, 0, step)
    setDraft(d => ({ ...d, temporal_events: steps,
      temporal_target: temporalTarget === from ? to : temporalTarget === to ? from : temporalTarget }))
  }
  const encoderAvailable = !!health.data && (multiModel || captionMode || health.data.queryEncoder !== 'disabled')
  const upload = useMutation({ mutationFn: imageApi.upload })

  useEffect(() => { localStorage.setItem(shortlistKey, JSON.stringify(shortlist)) }, [shortlist])
  useEffect(() => { if (onlySaved) setQuery(q => ({ ...q, shortlist_ids: shortlist, offset: 0 })) }, [shortlist, onlySaved])
  useEffect(() => { localStorage.setItem(historyKey, JSON.stringify(history)) }, [history])
  useEffect(() => {
    try {
      localStorage.setItem(questionHistoryKey, JSON.stringify(questionHistory))
      setHistoryStorageError(false)
    } catch {
      setHistoryStorageError(true)
    }
  }, [questionHistory])
  useEffect(() => { setActive(0) }, [query])
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const toggleSaved = (id: string) => setShortlist(ids => ids.includes(id) ? ids.filter(i => i !== id) : [...ids, id])
  const runSearch = (next = draft, savedOnly = onlySaved, record = true, nextDraft = next) => {
    const applied = { ...next, offset: 0, shortlist_ids: savedOnly ? shortlist : undefined }
    const entryId = record && !savedOnly && activeQuestion && !next.query_asset ? crypto.randomUUID() : undefined
    setHistoryId(entryId)
    setReplaying(false)
    setDraft(nextDraft); setQuery(applied)
    if (window.innerWidth <= 740 && panel !== 'agent') resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    // Uploaded assets belong to this backend session and are not persisted.
    if (!record || savedOnly || next.query_asset) return
    const entry = { ...next, offset: 0, shortlist_ids: undefined }
    if (activeQuestion) {
      setQuestionHistory(state => ({
        ...state,
        questions: state.questions.map(question => question.name === activeQuestion.name
          ? { ...question, searches: [{ ...entry, historyId: entryId }, ...question.searches].slice(0, 20) }
          : question),
      }))
    } else {
      setHistory(items => [entry, ...items].slice(0, 20))
    }
  }
  const newSearch = () => { setBackStack([]); runSearch() }
  const goBack = () => {
    const previous = backStack.at(-1)
    if (!previous) return
    setBackStack(stack => stack.slice(0, -1))
    setOnlySaved(previous.onlySaved)
    setHistoryId(previous.historyId); setReplaying(previous.replaying)
    // Keep whatever is in the form; only feedback given on the similar results is undone.
    setDraft(d => ({ ...d, positive_ids: previous.draft.positive_ids, negative_ids: previous.draft.negative_ids }))
    setQuery(previous.query)
  }
  const restoreSearch = (entry: QuestionSearch) => {
    setBackStack([])
    runSearch(searchRequest(entry), false, false)
    setHistoryId(entry.historyId)
    setReplaying(!!entry.rankings)
  }
  const openQuestion = (name: string) => {
    const question = questionHistory.questions.find(item => item.name === name)
    setQuestionHistory(state => ({
      active: name,
      questions: name && !question ? [...state.questions, { name, searches: [] }] : state.questions,
    }))
    setQuestionName('')
    setPreview(null)
    setUploadError('')
    setOnlySaved(false)
    setMessages([])
    setAgentHistory([])
    setAgentInstruction('')
    setPanel('search')
    restoreSearch(question?.searches[0] ?? emptyQuery)
    if (name && !question) setHistoryOpen(false)
  }
  const similar = (id: string) => {
    // Caption and Hybrid need text, so an image-only lookup falls back to Ensemble.
    const mode = draft.search_mode === 'temporal' ? singleFrameMode.current : draft.search_mode
    const textMode = mode === 'caption' || mode === 'hybrid'
    const next: ImageSearchRequest = { ...draft, reference_id: id, query_asset: undefined, text: '', hints: [], positive_ids: [], negative_ids: [],
      search_mode: textMode ? 'ensemble' : mode }
    setBackStack(stack => [...stack, { draft, query, historyId, replaying, onlySaved }].slice(-10))
    // Only the results change: the form keeps the user's text, hints and search mode.
    // Not recorded, so reopening a question brings back the written query.
    setSelected(null); runSearch(next, onlySaved, false, draft)
  }
  const feedback = (id: string, kind: 'positive_ids' | 'negative_ids') => {
    const other = kind === 'positive_ids' ? 'negative_ids' : 'positive_ids'
    const values = query[kind] ?? []
    const patch = { [kind]: values.includes(id) ? values.filter(i => i !== id) : [...values, id].slice(-100), [other]: (query[other] ?? []).filter(i => i !== id), offset: 0 }
    runSearch({ ...query, ...patch }, onlySaved, !!activeQuestion && !onlySaved)
    setDraft({ ...draft, ...patch })
  }
  const resetFeedback = () => {
    const patch = { positive_ids: [], negative_ids: [], offset: 0 }
    runSearch({ ...query, ...patch }, onlySaved, !!activeQuestion && !onlySaved)
    setDraft({ ...draft, ...patch })
  }
  const submitImage = (imageID: string) => {
    if (submitting.current || !session.connected || !session.evaluation_id) return
    submitting.current = true
    setSubmitMessage('')
    quickSubmit.mutate({ image_id: imageID })
  }
  const acceptImage = async (file?: File) => {
    if (!file) return
    setUploadError('')
    if (!file.type.startsWith('image/')) { setUploadError('Hãy chọn một file ảnh.'); return }
    try {
      const asset = await upload.mutateAsync(file)
      setPreview(URL.createObjectURL(file))
      setDraft(d => ({ ...d, query_asset: asset.asset, reference_id: undefined }))
    } catch (error) { setUploadError((error as Error).message) }
  }
  const clearImage = () => { setPreview(null); setDraft(d => ({ ...d, query_asset: undefined, reference_id: undefined })) }
  const items = results.data?.items
  const rankIndex = items?.findIndex(hit => hit.imageID === rankAnchor) ?? -1
  const selectRank = (index: number) => {
    const hit = items?.[index]
    if (hit) { setActive(index); openResult(hit.imageID) }
  }
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && ['s','g'].includes(event.key.toLowerCase()) && !selected && !historyOpen) {
        event.preventDefault()
        if (!event.repeat) { const next = event.key.toLowerCase() === 's' ? 'search' : 'agent'; setPanel(p => p === next ? null : next) }
        return
      }
      if (selected || historyOpen || event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey || (event.target instanceof HTMLElement && event.target.closest('input,textarea,select,button,a,[contenteditable="true"]'))) return
      if (!items?.length) return
      const delta: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns, ArrowUp: -columns }
      if (event.key in delta) { event.preventDefault(); setActive(i => Math.max(0, Math.min(items.length-1, i+delta[event.key]))) }
      if (event.key === 'Enter') { event.preventDefault(); openResult(items[active].imageID) }
      if (event.key.toLowerCase() === 's') { event.preventDefault(); toggleSaved(items[active].imageID) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [items, active, columns, selected, historyOpen])

  const addFilter = () => setDraft(d => ({ ...d, objects: [...d.objects, { label: facets.data?.labels[0] ?? 'person', min_count: 1 }] }))
  const updateFilter = (i: number, patch: Partial<ImageObjectFilter>) => setDraft(d => ({ ...d, objects: d.objects.map((f, j) => j === i ? { ...f, ...patch } : f) }))
  const changeOperator = (i: number, op: string) => {
    const f = draft.objects[i]
    const value = f.min_count === 0 ? f.max_count ?? 1 : f.min_count
    updateFilter(i, op === 'eq' ? { min_count: value, max_count: value } : op === 'lte' ? { min_count: 0, max_count: value } : op === 'range' ? { min_count: value, max_count: Math.max(value, f.max_count ?? value+1) } : { min_count: value, max_count: null })
  }
  const askAgent = async () => {
    if (temporalMode || !agentInstruction.trim() || agent.isPending) return
    const instruction = agentInstruction.trim()
    const snapshot = JSON.stringify(draft)
    setMessages(m => [...m, { role: 'user', text: instruction }])
    setAgentInstruction('')
    try {
      const answer = await agent.mutateAsync({ instruction, current: draft, history: agentHistory })
      setAgentHistory(h => [...h, `User: ${instruction}`, `Agent: ${answer.message}`].slice(-6))
      if (snapshot !== JSON.stringify(draftRef.current)) {
        setMessages(m => [...m, { role: 'assistant', text: 'Điều kiện đã thay đổi trong lúc agent chạy. Gửi lại yêu cầu để sửa trên điều kiện mới nhất.' }]); return
      }
      setMessages(m => [...m, { role: 'assistant', warnings: answer.warnings, text: `${answer.message} · ${answer.engine === 'local' ? 'Cục bộ · ' : answer.engine === 'cache' ? 'Cache · ' : (answer.engine === 'claude' ? 'Claude' : 'Codex') + ' (' + answer.model + ') · '}${(answer.elapsedMs/1000).toFixed(1)}s${answer.usage?.input_tokens !== undefined ? ` · ${answer.usage.input_tokens} input / ${answer.usage.output_tokens ?? 0} output token` : ''}` }])
      if (answer.plan ? answer.plan.tool === 'search_images' : !answer.needs_clarification) {
        runSearch(answer.query)
      }
    } catch (error) { setMessages(m => [...m, { role: 'assistant', text: (error as Error).message }]) }
  }
  const exportSaved = () => {
    const blob = new Blob([['imageID', ...shortlist].join('\n')], { type: 'text/csv;charset=utf-8' })
    const url = URL.createObjectURL(blob); const a = document.createElement('a'); a.href = url; a.download = 'image-shortlist.csv'; a.click(); URL.revokeObjectURL(url)
  }

  return <div className="app-shell image-app">
    <header className="app-header">
      <a href="/images" className="brand"><span className="brand-mark"><Sparkles size={16} /></span>IMAGE RETRIEVAL</a>
      <span className="muted small">{health.data ? `${health.data.images.toLocaleString()} ảnh · ${health.data.objects.toLocaleString()} objects` : 'Kết nối dữ liệu…'}</span>
      <span className="header-spacer" />
      <Button className={panel === 'search' ? 'primary sm' : 'sm'} aria-expanded={panel === 'search'} aria-controls="manual-search-panel" onClick={() => setPanel(p => p === 'search' ? null : 'search')}><Search size={14} />Tìm kiếm <kbd>Ctrl S</kbd></Button>
      <Button className={panel === 'agent' ? 'primary sm' : 'sm'} aria-expanded={panel === 'agent'} aria-controls="agent-chat-panel" onClick={() => setPanel(p => p === 'agent' ? null : 'agent')}><Sparkles size={14} />Agent <kbd>Ctrl G</kbd></Button>
      <Button className="sm" onClick={onAccount}>{session.connected ? `DRES · ${session.username}` : 'DRES'}</Button>
      <Button className="sm" disabled={!session.connected || !session.evaluation_id}
        onClick={() => { setSubmitMessage(''); setFrameOpen(true) }}><Send size={14} />Nộp frame</Button>
      <Button className="sm" disabled={!session.connected || !session.evaluation_id} title="Nộp câu trả lời QA dạng text" onClick={() => setQaOpen(true)}><Send size={14} />Nộp QA</Button>
      <Button className={onlySaved ? 'primary sm' : 'sm'} onClick={() => { setOnlySaved(v => !v); runSearch(draft, !onlySaved, false) }}><Star size={14} />Shortlist ({shortlist.length})</Button>
      <Button className="sm" onClick={() => setHistoryOpen(true)} title="Phiên câu và lịch sử tìm ảnh">
        {activeQuestion ? <span className="image-question-label">{activeQuestion.name}</span> : 'Lịch sử'}
      </Button>
      <Button className="sm" disabled={!shortlist.length} onClick={exportSaved}><Download size={14} />CSV</Button>
      <span className="api-status"><span className={`status-dot ${health.isSuccess ? 'online' : 'offline'}`} />{health.isSuccess ? 'Đã tải dữ liệu' : 'Mất kết nối'}</span>
    </header>
    <main className={`main-content image-workbench ${panel ? `has-${panel}` : ''}`}>
      {panel === 'search' && <aside ref={composerRef} id="manual-search-panel" aria-label="Tìm kiếm thủ công" className="image-composer panel">
        <div className="row"><h2 className="grow">Tìm ảnh</h2><Button className="icon sm" aria-label="Thu gọn tìm kiếm" onClick={() => setPanel(null)}><X size={15} /></Button></div>
        {health.isError && <p role="alert" className="image-error">Không kết nối được backend ảnh. Chạy search_api.py ở cổng 8100.</p>}
        <form className="stack" onSubmit={event => { event.preventDefault(); newSearch() }}>
          {(health.data?.captionSearch || temporalMode) && <div className="image-search-switch" aria-label="Kiểu tìm kiếm">
            <Button type="button" aria-pressed={!temporalMode} className={temporalMode ? 'sm' : 'primary sm'} onClick={() => setTemporal(false)}>Một ảnh</Button>
            <Button type="button" aria-pressed={temporalMode} className={temporalMode ? 'primary sm' : 'sm'} onClick={() => setTemporal(true)}>Temporal</Button>
          </div>}
          {temporalMode && <section className="image-temporal-editor" aria-label="Chuỗi sự kiện">
            <div className="row"><strong className="grow">Chuỗi sự kiện</strong><span className="small muted">Trước → sau</span></div>
            {temporalEvents.map((event, i) => <div className="image-temporal-step" key={i}>
              <div className="image-temporal-step-head">
                <label htmlFor={'temporal-step-' + i}>Bước {i + 1}</label>
                <button type="button" className="image-target-toggle" aria-pressed={i === temporalTarget} aria-label={'Chọn bước ' + (i + 1) + ' làm ảnh đích'}
                  onClick={() => setDraft(d => ({ ...d, temporal_target: i }))}>{i === temporalTarget ? 'Ảnh đích' : 'Chọn đích'}</button>
                <div className="image-step-actions">
                  <Button type="button" className="icon sm" aria-label={'Đưa bước ' + (i + 1) + ' lên'} disabled={i === 0}
                    onClick={() => moveTemporalStep(i, i - 1)}><ChevronUp size={15} /></Button>
                  <Button type="button" className="icon sm" aria-label={'Đưa bước ' + (i + 1) + ' xuống'} disabled={i === temporalEvents.length - 1}
                    onClick={() => moveTemporalStep(i, i + 1)}><ChevronDown size={15} /></Button>
                  {temporalEvents.length > 2 && <Button type="button" className="icon sm" aria-label={'Bỏ bước ' + (i + 1)}
                    onClick={() => setDraft(d => ({ ...d, temporal_events: temporalEvents.filter((_, j) => j !== i),
                      temporal_target: Math.min(temporalEvents.length - 2, temporalTarget - Number(i < temporalTarget)) }))}><X size={14} /></Button>}
                </div>
              </div>
              <textarea id={'temporal-step-' + i} aria-label={'Bước ' + (i + 1) + (i === temporalTarget ? ' · ảnh đích' : '')} required rows={2} maxLength={400} value={event}
                placeholder={i === temporalTarget ? 'Mô tả ảnh cần tìm' : 'Mô tả sự kiện'}
                onChange={e => setDraft(d => ({ ...d, temporal_events: temporalEvents.map((value, j) => j === i ? e.target.value : value) }))} />
            </div>)}
            <div className="row wrap image-temporal-options">
              <Button type="button" className="sm" disabled={temporalEvents.length >= 5}
                onClick={() => setDraft(d => ({ ...d, temporal_events: [...temporalEvents, ''] }))}>+ Thêm bước</Button>
              <label className="row small">Khoảng cách<select aria-label="Khoảng cách tối đa giữa hai bước" value={draft.temporal_max_gap ?? 60}
                onChange={e => setDraft(d => ({ ...d, temporal_max_gap: Number(e.target.value) }))}>
                {[15, 30, 60, 120].map(gap => <option key={gap} value={gap}>{gap} frame</option>)}
                <option value={0}>Không giới hạn</option>
              </select></label>
            </div>
            <span className="small muted">Trong cùng giờ · lọc theo ảnh đích</span>
          </section>}
          {!temporalMode && <label className="field">Mô tả nội dung<textarea rows={3} value={draft.text} onChange={e => setDraft(d => ({ ...d, text: e.target.value }))} placeholder="Ví dụ: người áo đỏ đứng cạnh bồn rửa…" disabled={!encoderAvailable} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); newSearch() } }} /></label>}
          {!temporalMode && (multiModel || captionMode) && <fieldset className="stack image-hints">
            <legend>Hint</legend>
            {(draft.hints ?? []).map((hint, index) => <div className="row" key={index}>
              <label className="field grow">Hint {index + 1}<textarea autoFocus rows={1} value={hint} onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); newSearch() } }} placeholder="Thêm một dấu hiệu để nhận ra đúng ảnh"
                onChange={event => setDraft(d => ({ ...d, hints: d.hints?.map((value, i) => i === index ? event.target.value : value) }))} />
              </label>
              <Button type="button" className="icon sm" aria-label={`Bỏ hint ${index + 1}`}
                onClick={() => setDraft(d => ({ ...d, hints: d.hints?.filter((_, i) => i !== index) }))}><X size={14} /></Button>
            </div>)}
            <Button type="button" className="sm" disabled={(draft.hints?.length ?? 0) >= 8}
              onClick={() => setDraft(d => ({ ...d, hints: [...(d.hints ?? []), ''] }))}>+ Thêm hint</Button>
          </fieldset>}
          <Button className="primary" type="submit" disabled={upload.isPending || (!!draft.query_asset && !encoderAvailable) || (temporalMode && temporalEvents.some(event => !event.trim()))}>{results.isFetching ? <Spinner /> : <Search size={16} />}{temporalMode ? 'Tìm theo chuỗi' : 'Tìm ảnh'}</Button>
          <details><summary>{{ fast: 'SigLIP2', '2b': 'Qwen 2B', '8b': 'Qwen 8B', ensemble: 'Ensemble', caption: 'Caption', hybrid: 'Hybrid', temporal: 'Temporal' }[draft.search_mode ?? 'fast']} · Top {draft.limit ?? 20}</summary><div className="stack">
            {!temporalMode && <label className="field">Model tìm kiếm<select value={draft.search_mode ?? 'fast'} onChange={e => {
              const mode = e.target.value as ImageSearchRequest['search_mode']
              setDraft(d => mode === 'caption'
                ? { ...d, search_mode: mode, reference_id: undefined, query_asset: undefined,
                    positive_ids: [], negative_ids: [], rerank: false, rerank_model: 'off' }
                : { ...d, search_mode: mode })
            }}>
              {availableModels.includes('siglip2') && <option value="fast">Nhanh · SigLIP2</option>}{availableModels.includes('qwen2b') && <option value="2b">Qwen 2B</option>}<option value="ensemble">Ensemble</option>
              {health.data?.captionSearch && <option value="caption">Caption · Qwen 4B</option>}
              {health.data?.captionSearch && multiModel && <option value="hybrid">Hybrid · Caption + Ảnh (RRF)</option>}
            </select></label>}
            {draft.search_mode === 'ensemble' && <div className="row wrap">
              {(Object.entries(embeddingLabels) as [EmbeddingModel, string][]).filter(([name]) => availableModels.includes(name)).map(([name, label]) => {
                const selected = draft.embedding_models ?? defaultEnsemble
                const checked = selected.includes(name)
                return <label key={name} className="row small"><input type="checkbox" checked={checked}
                  disabled={checked && selected.length === 1}
                  onChange={e => setDraft(d => ({ ...d, embedding_models: e.target.checked ? [...selected, name] : selected.filter(item => item !== name) }))} />{label}</label>
              })}
            </div>}
            {!captionMode && <label className="field">Reranker<select value={draft.rerank_model ?? (draft.rerank ? '2b' : 'off')}
              onChange={e => setDraft(d => ({ ...d, rerank_model: e.target.value as ImageSearchRequest['rerank_model'] }))}>
              <option value="off">Tắt</option><option value="2b">Qwen 2B</option>
            </select></label>}
          <label className="field">Top K · số ảnh trả về<select value={draft.limit ?? 20}
            onChange={e => setDraft(d => ({ ...d, limit: Number(e.target.value), offset: 0 }))}>
            {[1, 3, 5, 10, 20, 40, 60, 100, 120].map(value => <option key={value} value={value}>{value}</option>)}
          </select></label>
          {!temporalMode && (draft.rerank_model ?? (draft.rerank ? '2b' : 'off')) !== 'off' && <label className="field">Rerank K · số ảnh chấm lại<select value={draft.rerank_k ?? 5}
            onChange={e => setDraft(d => ({ ...d, rerank_k: Number(e.target.value) }))}>
            {[1, 3, 5, 10, 20, 50].map(value => <option key={value} value={value}>{value}</option>)}
          </select></label>}
          {!multiModel && !temporalMode && <p className="small muted">Xem trước cấu hình model. Bật profile multi để áp dụng.</p>}
          </div></details>
          <details><summary>{temporalMode ? 'Bộ lọc ảnh đích' : 'Ảnh tham chiếu và bộ lọc'}</summary><div className="stack">
          {!temporalMode && <>
          {!encoderAvailable && <p className="small muted">Chưa kết nối query encoder. Lọc dữ liệu và “Tìm tương tự” bằng ảnh trong tập đã dùng được.</p>}
          <div className="image-drop" tabIndex={0} onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void acceptImage(e.dataTransfer.files[0]) }} onPaste={e => { const file = Array.from(e.clipboardData.files).find(f => f.type.startsWith('image/')); if (file) { e.preventDefault(); void acceptImage(file) } }}>
            {preview ? <img src={preview} alt="Ảnh query" /> : draft.reference_id ? <img src={`/api/images/media/${encodeURIComponent(draft.reference_id)}?thumbnail=true`} alt="Ảnh tham chiếu" /> : <button type="button" className="image-drop-label" disabled={!encoderAvailable || upload.isPending} onClick={() => fileInput.current?.click()}><ImagePlus size={23} /><strong>Ảnh query</strong><span className="muted">Upload · kéo thả · Ctrl+V</span></button>}
            <input ref={fileInput} type="file" accept="image/*" hidden onChange={e => void acceptImage(e.target.files?.[0])} />
          </div>
          {(draft.reference_id || draft.query_asset) && <div className="row"><span className="small muted grow">{draft.reference_id ?? 'Ảnh upload'}</span><Button type="button" className="icon sm" aria-label="Bỏ ảnh query" onClick={clearImage}><Trash2 size={14} /></Button></div>}
          {upload.isPending && <Spinner />}{uploadError && <p role="alert" className="image-error">{uploadError}</p>}
          </>}
          <div className="image-filter-pair">
            <label className="field">Ngày<select value={draft.day ?? ''} onChange={e => setDraft(d => ({ ...d, day: e.target.value || undefined }))}><option value="">Tất cả</option>{facets.data?.days.map(x => <option key={x}>{x}</option>)}</select></label>
            <label className="field">Nguồn<select value={draft.source ?? ''} onChange={e => setDraft(d => ({ ...d, source: e.target.value || undefined }))}><option value="">Tất cả</option>{facets.data?.sources.map(x => <option key={x}>{x}</option>)}</select></label>
            <label className="field">Từ giờ<select value={draft.hour_from ?? ''} onChange={e => setDraft(d => ({ ...d, hour_from: e.target.value === '' ? undefined : Number(e.target.value) }))}><option value="">Không giới hạn</option>{Array.from({length:24}, (_, x) => <option key={x} value={x}>{hour(x)}</option>)}</select></label>
            <label className="field">Đến giờ<select value={draft.hour_to ?? ''} onChange={e => setDraft(d => ({ ...d, hour_to: e.target.value === '' ? undefined : Number(e.target.value) }))}><option value="">Không giới hạn</option>{Array.from({length:24}, (_, x) => <option key={x} value={x}>{hour(x)}</option>)}</select></label>
          </div>
          <div className="row"><strong className="grow">Object / color</strong><Button type="button" className="sm" onClick={addFilter} disabled={!facets.data || draft.objects.length >= 12}>+ Điều kiện</Button></div>

          {draft.objects.map((f, i) => <div className="image-object-filter" key={i}>
            <div className="image-object-filter-main">
            <select aria-label={`Object ${i+1}`} value={f.label} onChange={e => updateFilter(i, { label: e.target.value })}>{facets.data?.labels.map(x => <option key={x}>{x}</option>)}</select>
            <select aria-label={`Màu ${i+1}`} disabled={f.count_source === 'metadata'} value={f.color ?? ''} onChange={e => updateFilter(i, { color: e.target.value || undefined })}><option value="">Mọi màu</option>{facets.data?.colors.map(x => <option key={x}>{x}</option>)}</select>
            <Button type="button" className="icon sm" aria-label={`Bỏ điều kiện ${i+1}`} onClick={() => setDraft(d => ({ ...d, objects: d.objects.filter((_, j) => j !== i) }))}><X size={13} /></Button>
            </div><div className="image-object-filter-counts">
            <select aria-label={`So sánh số lượng ${i+1}`} value={countOperator(f)} onChange={e => changeOperator(i, e.target.value)}><option value="gte">Ít nhất ≥</option><option value="eq">Đúng =</option><option value="lte">Tối đa ≤</option><option value="range">Khoảng</option></select>
            <input aria-label={`Số lượng ${i+1}`} type="number" min={0} max={100} value={countOperator(f) === 'lte' ? f.max_count ?? 0 : f.min_count} onChange={e => { const n = Math.max(0, Math.min(100, Number(e.target.value))); updateFilter(i, countOperator(f) === 'eq' ? { min_count: n, max_count: n } : countOperator(f) === 'lte' ? { min_count: 0, max_count: n } : { min_count: n }) }} />
            {countOperator(f) === 'range' && <input aria-label={`Số lượng tối đa ${i+1}`} type="number" min={f.min_count} max={100} value={f.max_count ?? f.min_count} onChange={e => updateFilter(i, { max_count: Math.max(f.min_count, Math.min(100, Number(e.target.value))) })} />}
            </div><select aria-label={`Nguồn số đếm ${i+1}`} value={f.count_source ?? 'detected'} onChange={e => updateFilter(i, { count_source: e.target.value as 'detected' | 'metadata' })}><option value="detected">Detection mới · có màu</option><option value="metadata" disabled={!!f.color}>Metadata gốc · không có màu</option></select>
          </div>)}
          {!multiModel && !captionMode && <label className="row small"><input type="checkbox" checked={draft.rerank ?? false} disabled={!health.data?.queryReranker || health.data.queryReranker === 'disabled'} onChange={e => setDraft(d => ({ ...d, rerank: e.target.checked }))} />Qwen reranker</label>}
          </div></details>
          <Button type="button" onClick={() => { clearImage(); setOnlySaved(false); runSearch(emptyQuery, false, false) }}>Xóa điều kiện</Button>
        </form>
      </aside>}
      <section className="image-results" ref={resultsRef}>
        <div className="row image-results-toolbar"><div className="grow"><h1>{onlySaved ? 'Shortlist' : 'Khám phá ảnh'}</h1><span className="small muted">{results.data ? `${results.data.total.toLocaleString()} kết quả · ${results.data.reranked ? 'Qwen reranker' : results.data.ranked ? (query.search_mode === 'hybrid' ? 'RRF' : 'cosine similarity') : 'thứ tự ngày / giờ / frame'}${savedRanking ? ' · BXH đã lưu' : searchElapsedMs == null ? '' : ` · API ${(searchElapsedMs / 1000).toFixed(1)}s`}` : 'Đang tải…'}</span></div>
          <form className="row image-find-id" onSubmit={event => { event.preventDefault(); submitId() }}>
            <input aria-label="ID ảnh" placeholder="ID ảnh, ví dụ 12_320" value={idText} onChange={e => { setIdText(e.target.value); findById.reset() }} />
            <Button className="sm" type="submit" disabled={!idText.trim() || findById.isPending}>{findById.isPending ? <Spinner /> : <Search size={14} />}Mở ảnh</Button>
          </form>
          <label className="row small">Cột <input aria-label="Số cột" type="range" min={3} max={8} value={columns} onChange={e => setColumns(Number(e.target.value))} /></label>
          <Button className="sm" onClick={() => setFit(f => f === 'contain' ? 'cover' : 'contain')}>{fit}</Button>
        </div>
        {findById.isError && <p role="alert" className="image-error">Không mở được ảnh “{findById.variables}”. Kiểm tra lại ID; không phải số frame nào cũng có trong bộ dữ liệu.</p>}
        {backStack.length > 0 && <div className="row"><Button className="primary sm" onClick={goBack}><ArrowLeft size={14} />Quay lại kết quả trước</Button><span className="small muted">Đang xem ảnh tương tự. Bấm Tìm ảnh để chạy lại truy vấn trong ô tìm kiếm</span></div>}
        {((query.positive_ids?.length ?? 0) + (query.negative_ids?.length ?? 0) > 0) && <div className="row image-feedback-summary"><ThumbsUp size={13} />{query.positive_ids?.length ?? 0}<ThumbsDown size={13} />{query.negative_ids?.length ?? 0}<Button className="sm" onClick={resetFeedback}>Bỏ feedback</Button>{results.isFetching && <Spinner />}</div>}
        {submitMessage && <div className="row image-submit-status" role="status"><span className="grow">{submitMessage}</span><Button className="icon sm" aria-label="Ẩn trạng thái nộp bài" onClick={() => setSubmitMessage('')}><X size={13} /></Button></div>}
        {!!results.data?.failedModels?.length && <p role="status">Ensemble bỏ qua {results.data.failedModels.map(name => embeddingLabels[name]).join(', ')}.</p>}
        {results.isError && <div className="empty-state image-error" role="alert">{results.error.message}
          <Button onClick={() => void results.refetch()}>Thử lại</Button>
          {query.search_mode === 'hybrid' && results.error.message.includes('Worker caption') &&
            <Button onClick={() => runSearch({ ...query, search_mode: '2b' })}>Tìm bằng Qwen ảnh 2B</Button>}</div>}
        {historyStorageError && <p role="alert" className="image-error">Bộ nhớ trình duyệt không lưu được BXH mới. BXH này hiện chỉ còn trong tab.</p>}
        {results.isPending && <div className="empty-state"><Spinner />Đang tải ảnh…</div>}
        {results.data?.total === 0 && <div className="empty-state">{query.search_mode === 'temporal'
          ? 'Không có chuỗi hợp lệ. Thử tăng khoảng cách hoặc nới bộ lọc ảnh đích.'
          : 'Không có ảnh phù hợp. Thử giảm số điều kiện hoặc bỏ màu.'}</div>}
        <div className="keyframe-grid" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
          {items?.map((hit, i) => <article className={`keyframe-tile ${active === i ? 'active' : ''}`} key={hit.imageID} tabIndex={0} onFocus={() => setActive(i)} onClick={() => { setActive(i); openResult(hit.imageID) }} onDoubleClick={() => similar(hit.imageID)}>
            <RetryImage className={fit} src={hit.thumbnailUrl} alt={hit.imageID} loading="lazy" />
            <span className="rank-chip">#{query.offset+i+1}</span>
            <button className={`tile-star ${shortlist.includes(hit.imageID) ? 'active' : ''}`} aria-label={`Shortlist ${hit.imageID}`} onClick={e => { e.stopPropagation(); toggleSaved(hit.imageID) }}><Star size={15} fill={shortlist.includes(hit.imageID) ? 'currentColor' : 'none'} /></button>
            <div className="image-tile-actions" onClick={e => e.stopPropagation()} onDoubleClick={e => e.stopPropagation()}>
              {query.search_mode !== 'temporal' && <><button className={query.positive_ids?.includes(hit.imageID) ? 'liked' : ''} aria-label={`Like ${hit.imageID}`} aria-pressed={query.positive_ids?.includes(hit.imageID) ?? false} title="Like" onClick={() => feedback(hit.imageID, 'positive_ids')}><ThumbsUp size={15} /></button>
              <button className={query.negative_ids?.includes(hit.imageID) ? 'disliked' : ''} aria-label={`Dislike ${hit.imageID}`} aria-pressed={query.negative_ids?.includes(hit.imageID) ?? false} title="Dislike" onClick={() => feedback(hit.imageID, 'negative_ids')}><ThumbsDown size={15} /></button></>}
              <button aria-label={`Submit ${hit.imageID}`} title={session.connected ? 'Submit' : 'Đăng nhập DRES'} disabled={!session.connected || !session.evaluation_id || quickSubmit.isPending} onClick={() => submitImage(hit.imageID)}>{quickSubmit.isPending && quickSubmit.variables && 'image_id' in quickSubmit.variables && quickSubmit.variables.image_id === hit.imageID ? <Spinner /> : <Send size={15} />}</button>
            </div>
            <footer className="tile-overlay"><span>{hit.source} · {hour(hit.hour)}</span><span>f{hit.frame}{hit.temporalPath ? ' · Chuỗi ' + hit.temporalPath.length + ' bước' : ''}</span>{hit.score !== null && <span className="score-chip">{(hit.rerankScore ?? hit.score).toFixed(3)}</span>}</footer>
            {!!hit.constraintCounts?.length && <div className="image-count-evidence">{hit.constraintCounts.slice(0,2).map((f,j) => <span key={j}>{f.label}{f.color ? `/${f.color}` : ''}: {f.count} {f.source === 'metadata' ? '(gốc)' : ''}</span>)}</div>}
          </article>)}
        </div>
        <div className="row image-pagination">
          <span className="small muted grow">{replaying ? 'Chỉ hiện các trang BXH đã lưu' : 'Mũi tên: chọn ảnh · Enter: inspect · S: shortlist'}</span>
          <Button aria-label="Trang trước" disabled={query.offset === 0 || results.isFetching ||
            (replaying && !savedSearch?.rankings?.[Math.max(0, query.offset - query.limit)])}
            onClick={() => setQuery(q => ({ ...q, offset: Math.max(0, q.offset - q.limit) }))}><ArrowLeft size={14} /></Button>
          <span className="small">{Math.floor(query.offset / query.limit) + 1} / {Math.max(1, Math.ceil((results.data?.total ?? 0) / query.limit))}</span>
          <Button aria-label="Trang sau" disabled={query.offset + query.limit >= (results.data?.total ?? 0) || results.isFetching ||
            (replaying && !savedSearch?.rankings?.[query.offset + query.limit])}
            onClick={() => setQuery(q => ({ ...q, offset: q.offset + q.limit }))}><ArrowRight size={14} /></Button>
        </div>
      </section>
      {panel === 'agent' && <aside id="agent-chat-panel" aria-label="Chat agent tìm kiếm" className="image-chat panel">
        <div className="row"><div className="grow"><strong>Trợ lý tìm ảnh</strong><div className="small muted">Ctrl+G bật/tắt</div></div><Button className="icon sm" aria-label="Thu gọn agent" onClick={() => setPanel(null)}><X size={15} /></Button></div>
        <div className="image-chat-log" role="log" aria-label="Hội thoại tìm kiếm" aria-live="polite">
          {messages.map((message, i) => <div key={i} className={`image-chat-bubble ${message.role}`}><span className="small muted">{message.role === 'user' ? 'Bạn' : 'Trợ lý'}</span><p>{message.text}</p>{message.warnings?.map((w,j) => <p className="image-agent-warning small" key={j}>{w}</p>)}</div>)}
          {agent.isPending && <div className="image-chat-bubble assistant" role="status"><Spinner /> Đang hiểu yêu cầu…</div>}<div ref={chatEnd} />
        </div>
        <form className="image-chat-compose stack" onSubmit={e => { e.preventDefault(); void askAgent() }}>
          <textarea ref={chatInput} aria-label="Yêu cầu agent" rows={3} value={agentInstruction} onChange={e => setAgentInstruction(e.target.value)} placeholder="Mô tả ảnh hoặc chỉnh điều kiện…" onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void askAgent() } }} />
          <div className="row"><Button type="button" className="sm" disabled={agent.isPending || !messages.length} onClick={() => { setMessages([]); setAgentHistory([]) }}>Xóa chat</Button><span className="grow" /><Button type="submit" className="primary" disabled={temporalMode || agent.isPending || !agentInstruction.trim()}>{agent.isPending ? <Spinner /> : <Sparkles size={14} />}Hiểu & tìm</Button></div>
          <span className="small muted">{temporalMode ? "Chỉnh các bước trong thanh tìm kiếm Temporal." : "Enter gửi · Shift+Enter xuống dòng"}</span>
        </form>
      </aside>}
    </main>
    <ImageInspector temporalTarget={query.temporal_target} temporalEvents={query.temporal_events} rankItems={items} rankIndex={rankIndex} rankOffset={query.offset} onRank={selectRank} canSubmit={!!session.connected && !!session.evaluation_id && !quickSubmit.isPending} submitting={quickSubmit.isPending} onSubmit={submitImage} submitMessage={submitMessage} id={selected} onClose={() => setSelected(null)} onSelect={setSelected} onSimilar={similar} saved={!!selected && shortlist.includes(selected)} onSave={() => selected && toggleSaved(selected)} />
    <Dialog.Root open={historyOpen} onOpenChange={setHistoryOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="dialog-overlay" />
        <Dialog.Content className="dialog-content image-question-history">
          <div className="row">
            <Dialog.Title className="grow">Phiên câu</Dialog.Title>
            <Dialog.Close asChild><Button className="icon" aria-label="Đóng lịch sử"><X size={16} /></Button></Dialog.Close>
          </div>
          <Dialog.Description className="muted small">Mỗi phiên lưu 20 lượt tìm gần nhất cùng các trang BXH đã xem. Lượt dùng ảnh upload không được lưu.</Dialog.Description>
          <form className="row" onSubmit={event => {
            event.preventDefault()
            if (questionName.trim() && !agent.isPending && !upload.isPending) openQuestion(existingQuestion?.name ?? questionName.trim())
          }}>
            <input className="grow" aria-label="Tên câu" placeholder="Tên câu mới" maxLength={100}
              value={questionName} onChange={event => setQuestionName(event.target.value)} />
            <Button className="primary" type="submit" disabled={!questionName.trim() || agent.isPending || upload.isPending}>
              {existingQuestion ? 'Mở phiên' : 'Tạo phiên'}
            </Button>
          </form>
          <label className="field">Phiên đang xem
            <select value={activeQuestion?.name ?? ''} disabled={agent.isPending || upload.isPending}
              onChange={event => openQuestion(event.target.value)}>
              <option value="">Lịch sử chung</option>
              {questionHistory.questions.map(question => <option key={question.name}>{question.name}</option>)}
            </select>
          </label>
          <div className="stack image-question-searches">
            {!(activeQuestion?.searches ?? history).length && <p className="small muted">Chưa có truy vấn.</p>}
            {(activeQuestion?.searches ?? history).map((entry, index) =>
              <Button key={entry.historyId ?? index} disabled={agent.isPending || upload.isPending} onClick={() => {
                setPreview(null)
                setOnlySaved(false)
                setPanel('search')
                restoreSearch(entry)
                setHistoryOpen(false)
              }}>
                {(entry.search_mode === 'temporal' ? entry.temporal_events?.join(' → ') : entry.text) || entry.reference_id || `${entry.objects.length} điều kiện · ${entry.day ?? 'mọi ngày'} · ${entry.hour_from ?? '…'}–${entry.hour_to ?? '…'}h`}
                <span className="small muted">
                  {entry.rankings?.[0] ? `BXH · ${entry.rankings[0].total} ảnh` : entry.hints?.length ? `${entry.hints.length} hint` : ''}
                </span>
              </Button>)}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
    <Dialog.Root open={frameOpen} onOpenChange={setFrameOpen}>
      <Dialog.Portal>
        <Dialog.Overlay className="dialog-overlay" />
        <Dialog.Content className="dialog-content">
          <Dialog.Title>Nộp frame</Dialog.Title>
          <Dialog.Description className="sr-only">Gửi mã frame vào Evaluation đang chọn.</Dialog.Description>
          <form className="stack" onSubmit={event => {
            event.preventDefault()
            const frame = quickFrame.trim()
            if (frame) submitImage(/^\d{2}_\d+$/.test(frame) ? `day1_Kitchen_${frame}` : frame)
          }}>
            <label className="field">Mã frame
              <input autoFocus maxLength={200} placeholder="day1_Kitchen_11_3327" value={quickFrame}
                onChange={event => setQuickFrame(event.target.value)} />
            </label>
            {submitMessage && <p role="status">{submitMessage}</p>}
            <div className="row">
              <Dialog.Close asChild><Button type="button">Đóng</Button></Dialog.Close>
              <span className="grow" />
              <Button type="submit" className="primary"
                disabled={!quickFrame.trim() || !session.connected || !session.evaluation_id || quickSubmit.isPending}>
                {quickSubmit.isPending ? <Spinner /> : <Send size={14} />}Gửi frame
              </Button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
    <Dialog.Root open={qaOpen} onOpenChange={setQaOpen}><Dialog.Portal><Dialog.Overlay className="dialog-overlay" /><Dialog.Content className="dialog-content"><Dialog.Title>Nộp câu trả lời QA</Dialog.Title><Dialog.Description className="muted small">Gửi nguyên văn câu trả lời text vào Evaluation đang chọn.</Dialog.Description><form className="stack" onSubmit={event => { event.preventDefault(); if (qaText.trim()) qaSubmit.mutate(qaText.trim()) }}><label className="field">Câu trả lời<textarea autoFocus rows={4} maxLength={4000} value={qaText} onChange={event => setQaText(event.target.value)} placeholder="Tự nhập câu trả lời…" /></label>{qaSubmit.error && <p role="alert" className="image-error">{qaSubmit.error.message}</p>}<div className="row"><Button type="button" onClick={() => setQaOpen(false)}>Đóng</Button><span className="grow" /><Button type="submit" className="primary" disabled={!qaText.trim() || qaSubmit.isPending}>{qaSubmit.isPending ? <Spinner /> : <Send size={14} />}Gửi QA</Button></div></form></Dialog.Content></Dialog.Portal></Dialog.Root>
  </div>
}

function ImageInspector({ temporalTarget, temporalEvents, rankItems, rankIndex, rankOffset, onRank, canSubmit, submitting, onSubmit, submitMessage, id, onClose, onSelect, onSimilar, saved, onSave }: { temporalTarget?: number; temporalEvents?: string[]; rankItems?: ImageHit[]; rankIndex: number; rankOffset: number; onRank: (index: number) => void; canSubmit: boolean; submitting: boolean; onSubmit: (id: string) => void; submitMessage: string; id: string | null; onClose: () => void; onSelect: (id: string) => void; onSimilar: (id: string) => void; saved: boolean; onSave: () => void }) {
  const detail = useQuery({ queryKey: ['image-detail', id], queryFn: () => imageApi.detail(id!), enabled: !!id })
  const [object, setObject] = useState<DetectedObject | null>(null)
  const [maskOn, setMaskOn] = useState(false)
  const [timeline, setTimeline] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [playIndex, setPlayIndex] = useState(0)
  const [previewOnly, setPreviewOnly] = useState(false)
  const rankPicture = rankItems?.find(hit => hit.imageID === id)
  const temporalHit = rankItems?.[rankIndex]
  const temporalPath = temporalHit?.temporalPath
  const hasPreviousRank = rankIndex > 0
  const hasNextRank = rankIndex >= 0 && rankIndex + 1 < (rankItems?.length ?? 0)
  const moveRank = (direction: -1 | 1) => {
    if (direction < 0 ? hasPreviousRank : hasNextRank) {
      setPlaying(false)
      setTimeline(false)
      onRank(rankIndex + direction)
    }
  }
  const inspector = useRef<HTMLDivElement>(null)
  const data = detail.data
  const video = useQuery({ queryKey: ['image-video', data?.videoID], queryFn: () => imageApi.video(id!), enabled: !!data && !!id && (timeline || playing) })
  const clip = video.data?.items
  const clipFrame = playing ? clip?.[playIndex] : undefined
  useEffect(() => {
    if (!playing || !clip?.length) return
    const next = clip[playIndex + 1]
    if (!next) return
    let cancelled = false
    const timer = window.setTimeout(() => {
      const image = new Image()
      image.src = next.imageUrl
      void image.decode().catch(() => {}).then(() => {
        if (!cancelled) setPlayIndex(playIndex + 1)
      })
    }, 250)
    return () => { cancelled = true; window.clearTimeout(timer) }
  }, [playing, clip, playIndex])
  const toggleClip = () => {
    if (playing && clipFrame) onSelect(clipFrame.imageID)
    setTimeline(false)
    setPlayIndex(data?.videoFramePosition ?? 0)
    setPlaying(!playing)
  }
  useEffect(() => { if (timeline) inspector.current?.querySelector('.image-video-grid button.active')?.scrollIntoView({ block: 'center' }) }, [timeline, video.data, id])
  useEffect(() => { setObject(null); setMaskOn(false) }, [id])
  useEffect(() => { if (!id) { setTimeline(false); setPreviewOnly(false); setPlaying(false) } }, [id])
  useEffect(() => {
    if (!id) return
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || event.isComposing) return
      const target = event.target instanceof HTMLElement ? event.target : null
      if (target?.closest('input,textarea,select,[contenteditable="true"]')) return
      const dialog = target?.closest('[role="dialog"]')
      if (dialog && dialog !== inspector.current) return
      const key = event.key.toLowerCase()
      const arrow = event.key === 'ArrowLeft' || event.key === 'ArrowRight'
      if (!event.shiftKey && (arrow || key === 'a' || key === 'd')) {
        event.preventDefault(); event.stopPropagation()
        moveRank(event.key === 'ArrowLeft' || key === 'a' ? -1 : 1)
        return
      }
      if (!arrow) return
      event.preventDefault(); event.stopPropagation()
      const next = event.key === 'ArrowLeft' ? data?.previousImageID : data?.nextImageID
      if (next) { setPlaying(false); onSelect(next) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [id, data, onSelect, moveRank])
  const inspect = (imageID: string) => { setPlaying(false); setTimeline(false); onSelect(imageID) }
  return <Dialog.Root open={!!id} onOpenChange={open => { if (!open) onClose() }}><Dialog.Portal><Dialog.Overlay className="dialog-overlay" /><Dialog.Content ref={inspector} className={`dialog-content image-inspector ${timeline ? 'is-video-grid' : previewOnly ? 'is-preview' : ''}`}>
    <div className="row"><Dialog.Title className="grow">{timeline ? data?.videoID ?? id : id}</Dialog.Title><Dialog.Close asChild><Button className="icon" aria-label="Đóng inspector"><X size={17} /></Button></Dialog.Close></div>
    <Dialog.Description className="sr-only">Mũi tên trái, phải hoặc A, D đổi kết quả theo bảng xếp hạng. Shift cộng mũi tên đổi frame trong video.</Dialog.Description>
    <div className="row wrap image-rank-toolbar">
      <Button className="sm" aria-label="Kết quả trước" disabled={!hasPreviousRank} onClick={() => moveRank(-1)}><ArrowLeft size={14} />Hạng trước <kbd>←</kbd></Button>
      <span className="grow small muted">{rankIndex >= 0 ? `Hạng #${rankOffset + rankIndex + 1}${rankItems?.[rankIndex]?.imageID === id ? '' : ' · đang xem frame kề'}` : 'Kết quả tìm kiếm'}</span>
      <Button className="sm" aria-pressed={previewOnly && !timeline} onClick={() => { setPreviewOnly(!previewOnly || timeline); setTimeline(false) }}>{previewOnly && !timeline ? 'Chi tiết' : 'Preview'}</Button>
      <Button className="sm" aria-label="Kết quả sau" disabled={!hasNextRank} onClick={() => moveRank(1)}>Hạng sau <kbd>→</kbd><ArrowRight size={14} /></Button>
    </div>
    {!!temporalPath?.length && <div className="image-temporal-strip" aria-label="Các frame trong chuỗi">
      {temporalPath.map((step, i) => <button type="button" key={step.imageID}
        aria-pressed={id === step.imageID} onClick={() => inspect(step.imageID)}>
        <img src={step.thumbnailUrl} alt="" />
        <span>Bước {i + 1}{i === (temporalTarget ?? 1) ? ' · Đích' : ''} · f{step.frame}</span>
        <span className="small muted">{temporalEvents?.[i]}</span>
      </button>)}
    </div>}
    {detail.isPending && !rankPicture && <Spinner />}{detail.isError && <p role="alert">{detail.error.message}</p>}
    {!data && rankPicture && <div className="image-inspector-picture"><img src={rankPicture.imageUrl} alt={rankPicture.imageID} /></div>}
    {data && <>
      <div className="row wrap image-video-toolbar">
        <Button className="sm" aria-label="Frame trước" title="Shift + ←" disabled={!data.previousImageID} onClick={() => data.previousImageID && inspect(data.previousImageID)}>Frame −1</Button>
        <span className="grow small muted">{data.videoID} · {data.videoFramePosition+1}/{data.videoFrameCount} · f{data.frame}</span>
        <Button className={timeline ? 'primary sm' : 'sm'} onClick={() => { setPlaying(false); setTimeline(v => !v) }}><Grid3X3 size={15} />{timeline ? 'Xem ảnh' : 'Tất cả frame'}</Button>
        <Button className="sm" onClick={toggleClip}>{playing ? 'Dừng clip' : 'Phát clip · 4 fps'}</Button>
        <Button className="sm" aria-label="Frame sau" title="Shift + →" disabled={!data.nextImageID} onClick={() => data.nextImageID && inspect(data.nextImageID)}>Frame +1</Button>
      </div>
      {playing ? <div className="image-clip">
        {video.isPending && <Spinner />}
        {video.isError && <p role="alert">{video.error.message}</p>}
        {clipFrame && clip && <>
          <img className="image-clip-frame" src={clipFrame.imageUrl} alt={clipFrame.imageID} />
          <div className="row wrap image-clip-controls">
            <Button className="sm" disabled={playIndex === 0}
              onClick={() => setPlayIndex(Math.max(0, playIndex - 10))}>Lùi 10 frame</Button>
            <input className="grow" type="range" aria-label="Tua clip" min={0} max={clip.length - 1}
              value={playIndex} onChange={event => setPlayIndex(Number(event.target.value))} />
            <span className="small muted">Frame {playIndex + 1}/{clip.length}</span>
            <Button className="sm" disabled={playIndex === clip.length - 1}
              onClick={() => setPlayIndex(Math.min(clip.length - 1, playIndex + 10))}>Tiến 10 frame</Button>
            {playIndex + 1 === clip.length && <Button onClick={() => setPlayIndex(0)}>Phát lại</Button>}
          </div>
        </>}
      </div> : timeline ? <div className="image-video-grid" aria-label="Tất cả frame trong video">
        {video.isPending && <Spinner />}{video.isError && <p role="alert">{video.error.message}</p>}
        {video.data?.items.map(hit => <button key={hit.imageID} aria-label={`Xem frame ${hit.frame}`} className={hit.imageID === id ? 'active' : ''} onClick={() => inspect(hit.imageID)}><img src={hit.thumbnailUrl} alt={hit.imageID} loading="lazy" /><span>f{hit.frame}</span></button>)}
      </div> : <><div className="image-inspector-body"><div className="image-inspector-picture"><img src={data.imageUrl} alt={data.imageID} />{!previewOnly && object && maskOn && <img className="image-mask-layer" src={`/api/images/mask/${encodeURIComponent(object.instance_id)}`} alt={`Mask ${object.label}`} />}</div><aside className="stack image-inspector-meta" hidden={previewOnly}>
        <div className="row wrap"><Button className="primary" onClick={() => onSimilar(data.imageID)}><Search size={14} />Tìm tương tự</Button><Button onClick={onSave}><Star size={14} fill={saved ? 'currentColor' : 'none'} />{saved ? 'Đã lưu' : 'Lưu'}</Button><Button disabled={!canSubmit} onClick={() => onSubmit(temporalPath ? temporalHit.imageID : data.imageID)}>{submitting ? <Spinner /> : <Send size={14} />}{temporalPath ? 'Gửi ảnh đích' : 'Gửi DRES'}</Button></div>
        {submitMessage && <p role="status">{submitMessage}</p>}
        <strong>{data.objects.length} objects</strong>
        <div className="image-object-list">{data.objects.map(obj => <button key={obj.instance_id} className={`image-object-row ${object?.instance_id === obj.instance_id ? 'active' : ''}`} onClick={() => { setObject(obj); setMaskOn(true) }}><strong>{obj.label}</strong><span>{(obj.confidence*100).toFixed(0)}%</span><span>{Object.entries(obj.colors).filter(([, fraction]) => fraction >= .1).map(([name, fraction]) => `${name} ${(fraction*100).toFixed(0)}%`).join(' · ')}</span></button>)}</div>
        {object && <Button className="sm" onClick={() => setMaskOn(v => !v)}>{maskOn ? 'Ẩn' : 'Hiện'} mask {object.label}</Button>}
        <details><summary>Số đếm</summary><table className="image-count-table"><thead><tr><th>Object</th><th>Detection</th><th>Metadata</th></tr></thead><tbody>{Array.from(new Set([...Object.keys(data.objectCounts), ...Object.keys(data.metadataObjectCounts ?? {})])).sort().map(label => <tr key={label}><td>{label}</td><td>{data.objectCounts[label] ?? 0}</td><td>{data.metadataObjectCounts?.[label] ?? '—'}</td></tr>)}</tbody></table></details>
        <details><summary>Mô tả</summary><p className="small muted">{data.originalDescription}</p></details>
      </aside></div><div className="image-neighbors" hidden={previewOnly}>{data.neighbors.map((hit: ImageHit) => <button key={hit.imageID} className={hit.imageID === id ? 'active' : ''} onClick={() => inspect(hit.imageID)}><img src={hit.thumbnailUrl} alt={hit.imageID} /><span>f{hit.frame}</span></button>)}</div></>}
    </>}
  </Dialog.Content></Dialog.Portal></Dialog.Root>
}
