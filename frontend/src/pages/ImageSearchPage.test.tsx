import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { imageApi } from '../api/imageSearch'
import { ImageSearchPage } from './ImageSearchPage'

const hits = ['a','b'].map((imageID, frame) => ({ imageID, frame, day: 'day1', source: 'Kitchen', hour: 8, batch: 'Batch1', videoID: 'day1_Kitchen_08', score: null, thumbnailUrl: '/a.jpg', imageUrl: '/a.jpg', objectCounts: {}, metadataObjectCounts: {} }))

function mount() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  return render(<QueryClientProvider client={client}><ImageSearchPage /></QueryClientProvider>)
}

beforeEach(() => {
  sessionStorage.clear(); localStorage.clear()
  Object.defineProperty(HTMLElement.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  vi.spyOn(imageApi, 'dresSession').mockResolvedValue({ connected: false })
  vi.spyOn(imageApi, 'health').mockResolvedValue({ status: 'ok', images: 5000, objects: 111085, queryEncoder: 'remote', model: 'Qwen' })
  vi.spyOn(imageApi, 'facets').mockResolvedValue({ days: ['day1'], sources: ['Kitchen'], labels: ['person'], colors: ['red'], hours: [8,9] })
  vi.spyOn(imageApi, 'search').mockResolvedValue({ items: [], total: 0, ranked: false, offset: 0, limit: 60 })
})
afterEach(() => vi.restoreAllMocks())

describe('image workbench entry and shortcuts', () => {
  it('searches a temporal sequence and opens evidence for the selected target', async () => {
    sessionStorage.setItem('image-practice', 'true')
    vi.mocked(imageApi.health).mockResolvedValue({
      status: 'ok', images: 2, objects: 0, queryEncoder: 'disabled',
      model: 'Qwen', captionSearch: true,
    })
    vi.mocked(imageApi.search).mockImplementation(async request => ({
      items: request.search_mode === 'temporal' ? [{ ...hits[1], temporalPath: hits }] : [],
      total: request.search_mode === 'temporal' ? 1 : 0,
      ranked: request.search_mode === 'temporal', offset: 0, limit: request.limit,
    }))
    vi.spyOn(imageApi, 'detail').mockImplementation(async id => ({
      ...hits[id === 'a' ? 0 : 1], objects: [], neighbors: [], originalDescription: '',
      videoFrameCount: 2, videoFramePosition: id === 'a' ? 0 : 1, previousImageID: null, nextImageID: null,
    }))
    mount()
    fireEvent.click(await screen.findByRole('button', { name: 'Temporal' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Bước 1' }), { target: { value: 'Cầm ấm trà' } })
    fireEvent.change(screen.getByRole('textbox', { name: 'Bước 2 · ảnh đích' }), { target: { value: 'Rửa chén' } })
    fireEvent.click(screen.getByRole('button', { name: 'Tìm theo chuỗi' }))
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({
      search_mode: 'temporal', temporal_events: ['Cầm ấm trà', 'Rửa chén'], temporal_target: 1,
    })))
    fireEvent.click(await screen.findByRole('img', { name: 'b' }))
    const evidence = await screen.findByRole('button', { name: /Bước 1.*Cầm ấm trà/ })
    fireEvent.click(evidence)
    expect(await screen.findByRole('heading', { name: 'a' })).toBeVisible()
    expect(evidence).toHaveAttribute('aria-pressed', 'true')
  })

  it('keeps named question searches separate and restores them after reload', async () => {
    sessionStorage.setItem('image-practice', 'true')
    vi.mocked(imageApi.health).mockResolvedValue({
      status: 'ok', images: 5000, objects: 111085, queryEncoder: 'remote',
      model: 'Qwen', multiModel: true, captionSearch: true,
    })
    vi.mocked(imageApi.search).mockImplementation(async request => ({
      items: request.text === 'Áo xanh' ? [...hits].reverse() : [],
      total: request.text === 'Áo xanh' ? 21 : 0,
      offset: request.offset, limit: request.limit, ranked: true,
    }))
    const view = mount()
    const create = (name: string) => {
      fireEvent.change(screen.getByLabelText('Tên câu'), { target: { value: name } })
      fireEvent.click(screen.getByRole('button', { name: 'Tạo phiên' }))
    }
    fireEvent.click(await screen.findByRole('button', { name: 'Lịch sử' }))
    create('Câu 1')
    const queryInput = await screen.findByLabelText('Mô tả nội dung')
    fireEvent.change(queryInput, { target: { value: 'Áo xanh' } })
    fireEvent.click(screen.getByRole('button', { name: '+ Thêm hint' }))
    fireEvent.change(screen.getByLabelText('Hint 1'), { target: { value: 'Cầm cốc' } })
    fireEvent.keyDown(screen.getByLabelText('Mô tả nội dung'), { key: 'Enter' })
    await screen.findByRole('img', { name: 'b' })
    const pageTwo = screen.getByRole('button', { name: 'Trang sau' })
    fireEvent.click(pageTwo)
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 20 })))
    await waitFor(() => expect(pageTwo).toBeDisabled())
    fireEvent.click(screen.getByRole('button', { name: 'Câu 1' }))
    create('Câu 2')
    expect(screen.getByLabelText('Mô tả nội dung')).toHaveValue('')
    fireEvent.change(screen.getByLabelText('Mô tả nội dung'), { target: { value: 'Áo đỏ' } })
    fireEvent.keyDown(screen.getByLabelText('Mô tả nội dung'), { key: 'Enter' })
    view.unmount()

    mount()
    expect(await screen.findByLabelText('Mô tả nội dung')).toHaveValue('Áo đỏ')
    fireEvent.click(screen.getByRole('button', { name: 'Câu 2' }))
    fireEvent.change(screen.getByLabelText('Phiên đang xem'), { target: { value: 'Câu 1' } })
    expect(screen.queryByRole('button', { name: 'Áo đỏ' })).not.toBeInTheDocument()
    const calls = vi.mocked(imageApi.search).mock.calls.length
    fireEvent.click(screen.getByRole('button', { name: /Áo xanh.*BXH/ }))
    expect(screen.getByLabelText('Hint 1')).toHaveValue('Cầm cốc')
    expect(screen.getAllByRole('img').map(img => img.getAttribute('alt'))).toEqual(['b', 'a'])
    fireEvent.click(screen.getByRole('button', { name: 'Trang sau' }))
    expect(screen.getByText('2 / 2')).toBeVisible()
    expect(vi.mocked(imageApi.search).mock.calls).toHaveLength(calls)
  })

  it('changes vector feedback without opening the inspector and submits directly', async () => {
    vi.mocked(imageApi.dresSession).mockResolvedValue({ connected: true, username: 'tester', evaluation_id: 'run1' })
    vi.mocked(imageApi.search).mockResolvedValue({ items: hits, total: 2, ranked: false, offset: 0, limit: 60 })
    vi.spyOn(imageApi, 'dresSubmit').mockResolvedValue({ http_status: 202, status: true, description: 'Pending' })
    mount()
    fireEvent.click(await screen.findByRole('button', { name: 'Like a' }))
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ positive_ids: ['a'], negative_ids: [] })))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: 'Dislike a' }))
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ positive_ids: [], negative_ids: ['a'] })))
    fireEvent.click(await screen.findByRole('button', { name: 'Submit a' }))
    await waitFor(() => expect(imageApi.dresSubmit).toHaveBeenCalledWith({ image_id: 'a' }, expect.anything()))
    fireEvent.click(await screen.findByRole('button', { name: 'Nộp frame' }))
    fireEvent.change(screen.getByLabelText('Mã frame'), { target: { value: 'day1_Kitchen_11_3327' } })
    fireEvent.click(screen.getByRole('button', { name: 'Gửi frame' }))
    await waitFor(() => expect(imageApi.dresSubmit).toHaveBeenCalledWith({ image_id: 'day1_Kitchen_11_3327' }, expect.anything()))
    fireEvent.click(screen.getByRole('button', { name: /^Đóng$/ }))
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    vi.spyOn(imageApi, 'detail').mockResolvedValue({ ...hits[1], objects: [], neighbors: hits, originalDescription: '', videoFrameCount: 2, videoFramePosition: 1, previousImageID: 'a', nextImageID: null })
    fireEvent.click(screen.getByRole('img', { name: 'b' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Gửi DRES' }))
    await waitFor(() => expect(imageApi.dresSubmit).toHaveBeenCalledWith({ image_id: 'b' }, expect.anything()))
    expect(screen.getAllByRole('dialog')).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: 'Đóng inspector' }))
    fireEvent.click(screen.getByRole('button', { name: 'Bỏ feedback' }))
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ positive_ids: [], negative_ids: [] })))
  })

  it('navigates neighbors with arrows and opens a dedicated video grid', async () => {
    sessionStorage.setItem('image-practice', 'true')
    vi.mocked(imageApi.search).mockResolvedValue({ items: hits, total: 2, ranked: false, offset: 0, limit: 60 })
    vi.spyOn(imageApi, 'detail').mockImplementation(async id => ({ ...hits[id === 'a' ? 0 : 1], objects: [], neighbors: hits, originalDescription: '', videoFrameCount: 2, videoFramePosition: id === 'a' ? 0 : 1, previousImageID: id === 'a' ? null : 'a', nextImageID: id === 'a' ? 'b' : null }))
    vi.spyOn(imageApi, 'video').mockResolvedValue({ videoID: 'day1_Kitchen_08', items: hits })
    mount()
    fireEvent.click(await screen.findByRole('img', { name: 'a' }))
    expect(await screen.findByRole('button', { name: 'Frame trước' })).toBeDisabled()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Đóng inspector' }), { key: 'ArrowRight', shiftKey: true })
    expect(await screen.findByRole('heading', { name: 'b' })).toBeVisible()
    await waitFor(() => expect(screen.getByRole('button', { name: 'Frame sau' })).toBeDisabled())
    fireEvent.click(screen.getByRole('button', { name: 'Tất cả frame' }))
    expect(await screen.findByRole('button', { name: 'Xem frame 0' })).toBeVisible()
    expect(screen.queryByRole('button', { name: 'Tìm tương tự' })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Xem frame 0' }))
    expect(await screen.findByRole('heading', { name: 'a' })).toBeVisible()
    expect(await screen.findByRole('button', { name: 'Tìm tương tự' })).toBeVisible()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Đóng inspector' }), { key: 'ArrowLeft' })
    expect(screen.getByRole('heading', { name: 'a' })).toBeVisible()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Đóng inspector' }), { key: 'ArrowRight' })
    expect(await screen.findByRole('heading', { name: 'b' })).toBeVisible()
    fireEvent.click(await screen.findByRole('button', { name: /Phát clip/ }))
    expect(await screen.findByText('Frame 2/2')).toBeVisible()
    expect(screen.getByRole('button', { name: 'Tiến 10 frame' })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: 'Lùi 10 frame' }))
    expect(screen.getByText('Frame 1/2')).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Tiến 10 frame' }))
    expect(screen.getByRole('slider', { name: 'Tua clip' })).toHaveValue('1')
    fireEvent.click(screen.getByRole('button', { name: 'Dừng clip' }))
    expect(screen.getByRole('heading', { name: 'b' })).toBeVisible()
  })

  it('restores the earlier query after a similar-image search', async () => {
    sessionStorage.setItem('image-practice', 'true')
    vi.mocked(imageApi.search).mockResolvedValue({ items: hits, total: 2, ranked: false, offset: 0, limit: 20 })
    vi.spyOn(imageApi, 'detail').mockResolvedValue({ ...hits[0], objects: [], neighbors: hits, originalDescription: '', videoFrameCount: 2, videoFramePosition: 0, previousImageID: null, nextImageID: 'b' })
    mount()
    const input = await screen.findByRole('textbox', { name: 'Mô tả nội dung' })
    fireEvent.change(input, { target: { value: 'Keep my scene' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('img', { name: 'a' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Tìm tương tự' }))
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ reference_id: 'a', text: '' })))
    expect(await screen.findByRole('button', { name: 'Quay lại kết quả trước' })).toBeVisible()
    expect(screen.getByRole('textbox', { name: 'Mô tả nội dung' })).toHaveValue('Keep my scene')
    fireEvent.click(screen.getByRole('button', { name: 'Quay lại kết quả trước' }))
    expect(screen.getByRole('textbox', { name: 'Mô tả nội dung' })).toHaveValue('Keep my scene')
    expect(screen.queryByRole('button', { name: 'Quay lại kết quả trước' })).not.toBeInTheDocument()
  })
  it('opens an image by ID without changing the query', async () => {
    sessionStorage.setItem('image-practice', 'true')
    vi.spyOn(imageApi, 'facets').mockResolvedValue({ days: ['day1'], sources: ['Kitchen'], labels: [], colors: [], hours: [9] })
    const detail = vi.spyOn(imageApi, 'detail').mockResolvedValue({ ...hits[0], objects: [], neighbors: hits, originalDescription: '', videoFrameCount: 2, videoFramePosition: 0, previousImageID: null, nextImageID: null })
    mount()
    const input = await screen.findByRole('textbox', { name: 'Mô tả nội dung' })
    fireEvent.change(input, { target: { value: 'Keep my scene' } })
    const searches = vi.mocked(imageApi.search).mock.calls.length
    await waitFor(() => expect(imageApi.facets).toHaveBeenCalled())
    fireEvent.change(screen.getByRole('textbox', { name: 'ID ảnh' }), { target: { value: '  9_1311.jpg ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Mở ảnh' }))
    expect(await screen.findByRole('heading', { name: 'a' })).toBeVisible()
    expect(detail).toHaveBeenCalledWith('day1_Kitchen_09_1311', expect.anything())
    fireEvent.click(screen.getByRole('button', { name: 'Đóng inspector' }))
    expect(input).toHaveValue('Keep my scene')
    expect(vi.mocked(imageApi.search).mock.calls.length).toBe(searches)
    detail.mockRejectedValue(new Error('Not Found'))
    fireEvent.change(screen.getByRole('textbox', { name: 'ID ảnh' }), { target: { value: 'day1_kitchen_12_999999' } })
    fireEvent.click(screen.getByRole('button', { name: 'Mở ảnh' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('day1_Kitchen_12_999999')
  })

  it('shows DRES entry first and allows practice without credentials', async () => {
    mount()
    expect(await screen.findByRole('heading', { name: 'Đăng nhập DRES' })).toBeVisible()
    expect(imageApi.search).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Luyện tập' }))
    expect(await screen.findByRole('heading', { name: 'Khám phá ảnh' })).toBeVisible()
    expect(screen.queryByLabelText('Yêu cầu agent')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Mô tả nội dung')).toBeVisible()
  })

  it('toggles independent search and chat panels even from a focused input', async () => {
    sessionStorage.setItem('image-practice', 'true')
    mount()
    await screen.findByRole('heading', { name: 'Khám phá ảnh' })
    fireEvent.keyDown(window, { key: 's', ctrlKey: true })
    const event = new KeyboardEvent('keydown', { key: 's', ctrlKey: true, bubbles: true, cancelable: true })
    fireEvent(window, event)
    expect(event.defaultPrevented).toBe(true)
    const input=screen.getByRole('textbox', { name: 'Mô tả nội dung' })
    fireEvent.change(input, { target: { value: 'Keep my scene' } })
    expect(screen.queryByLabelText('Yêu cầu agent')).not.toBeInTheDocument()
    fireEvent.keyDown(input, { key: 's', ctrlKey: true })
    expect(screen.queryByLabelText('Mô tả nội dung')).not.toBeInTheDocument()
    fireEvent.keyDown(window, { key: 'g', ctrlKey: true })
    const chat=screen.getByRole('textbox', { name: 'Yêu cầu agent' })
    fireEvent.change(chat, { target: { value: 'đúng 2 người' } })
    fireEvent.keyDown(chat, { key: 'g', ctrlKey: true })
    expect(screen.queryByLabelText('Yêu cầu agent')).not.toBeInTheDocument()
    fireEvent.keyDown(window, { key: 'g', ctrlKey: true })
    expect(screen.getByLabelText('Yêu cầu agent')).toHaveValue('đúng 2 người')
    fireEvent.keyDown(window, { key: 's', ctrlKey: true })
    expect(screen.getByLabelText('Mô tả nội dung')).toHaveValue('Keep my scene')
  })

  it('enters the automatically selected evaluation and keeps credentials out of browser storage', async () => {
    const runs=[{ id: 'run1', name: 'Thi thử', status: 'ACTIVE' }]
    vi.spyOn(imageApi, 'dresLogin').mockResolvedValue({ connected: true, username: 'tester', server: 'https://dres.test', evaluation_id: 'run1', evaluations: runs })
    vi.spyOn(imageApi, 'dresRuns').mockResolvedValue(runs)
    vi.spyOn(imageApi, 'dresSelect').mockResolvedValue({ connected: true, username: 'tester', server: 'https://dres.test', evaluation_id: 'run1' })
    mount()
    fireEvent.change(await screen.findByLabelText('Server URL'), { target: { value: 'https://dres.test' } })
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'tester' } })
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'private-password' } })
    fireEvent.click(screen.getByRole('button', { name: 'Đăng nhập DRES' }))
    expect(await screen.findByRole('heading', { name: 'Khám phá ảnh' })).toBeVisible()
    expect(screen.getByRole('button', { name: 'DRES · tester' })).toBeVisible()
    expect(localStorage.getItem('image-dres-server')).toBe('https://dres.test')
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain('private-password')
    expect(imageApi.dresSelect).not.toHaveBeenCalled()
  })

  it('keeps user and assistant turns when chat is collapsed and reopened', async () => {
    sessionStorage.setItem('image-practice', 'true')
    vi.spyOn(imageApi, 'parse').mockResolvedValue({ model: 'gpt-6-luna', engine: 'codex', message: 'Đã chỉnh số người.', warnings: [], needs_clarification: false, plan: { state: 'ready', tool: 'search_images' }, query: { text: '', hints: ['A white-shirted person sits on the sofa.'], objects: [{ label: 'person', min_count: 2, max_count: 2 }], offset: 0, limit: 60 }, elapsedMs: 0, usage: { input_tokens: 0, output_tokens: 0 } })
    mount()
    await screen.findByRole('heading', { name: 'Khám phá ảnh' })
    fireEvent.keyDown(window, { key: 'g', ctrlKey: true })
    const input=screen.getByLabelText('Yêu cầu agent')
    fireEvent.change(input, { target: { value: 'đúng 2 người' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(await screen.findByText(/Đã chỉnh số người/)).toBeVisible()
    expect(screen.getByRole('log')).toHaveTextContent('đúng 2 người')
    fireEvent.keyDown(input, { key: 'g', ctrlKey: true })
    fireEvent.keyDown(window, { key: 'g', ctrlKey: true })
    expect(screen.getByRole('log')).toHaveTextContent('Đã chỉnh số người')
    await waitFor(() => expect(imageApi.search).toHaveBeenLastCalledWith(expect.objectContaining({ hints: ['A white-shirted person sits on the sofa.'], objects: [{ label: 'person', min_count: 2, max_count: 2 }] })))
  })
})
