<script setup>
import { computed } from 'vue'

const props = defineProps({
  text: {
    type: String,
    default: '',
  },
  emptyText: {
    type: String,
    default: '未返回结构化结果。',
  },
  density: {
    type: String,
    default: 'normal',
  },
})

const renderedBlocks = computed(() => formatContentBlocks(props.text, props.emptyText))
const contentClasses = computed(() => ['answer-content', `answer-content-${props.density || 'normal'}`])

const URL_PATTERN_SOURCE = 'https?:\\/\\/[^\\s<>"\']+'
const TRAILING_URL_PUNCTUATION = /[),.，。；;:：!?！？\]}]+$/
const TABLE_SEPARATOR_CELL_PATTERN = /^:?-{3,}:?$/
const LIST_MARKER_PATTERN = /^((?:[-*+])|(?:\d+[.)]))\s+(.+)$/
const HEADING_PATTERN = /^(#{1,6})\s+(.+)$/

function splitUrlToken(rawUrl) {
  const value = String(rawUrl || '')
  const trailing = value.match(TRAILING_URL_PUNCTUATION)?.[0] || ''
  const cleanUrl = trailing ? value.slice(0, -trailing.length) : value
  return {
    url: cleanUrl,
    trailing,
    hasTrailing: Boolean(trailing),
  }
}

function pushTextSegment(segments, text) {
  const value = String(text || '')
  if (!value) {
    return
  }
  const previous = segments[segments.length - 1]
  if (previous?.type === 'text') {
    previous.text = `${previous.text}${value}`
    return
  }
  segments.push({ type: 'text', text: value })
}

function buildInlineSegments(text) {
  const source = String(text || '')
  const segments = []
  let index = 0
  const urlAtStart = new RegExp(`^${URL_PATTERN_SOURCE}`, 'i')

  while (index < source.length) {
    const remaining = source.slice(index)
    const markdownLink = remaining.match(/^\[([^\]\n]{1,240})\]\((https?:\/\/[^)\s]+)\)/i)
    if (markdownLink) {
      segments.push({ type: 'link', text: markdownLink[1], href: splitUrlToken(markdownLink[2]).url })
      index += markdownLink[0].length
      continue
    }

    const urlMatch = remaining.match(urlAtStart)
    if (urlMatch) {
      const token = splitUrlToken(urlMatch[0])
      if (token.url) {
        segments.push({ type: 'link', text: token.url, href: token.url })
      }
      if (token.hasTrailing) {
        pushTextSegment(segments, token.trailing)
      }
      index += urlMatch[0].length
      continue
    }

    if (source[index] === '`') {
      const closingIndex = source.indexOf('`', index + 1)
      if (closingIndex > index + 1) {
        segments.push({ type: 'code', text: source.slice(index + 1, closingIndex) })
        index = closingIndex + 1
        continue
      }
    }

    const strong = remaining.match(/^\*\*([^\n*][^\n]*?)\*\*/)
    if (strong) {
      segments.push({ type: 'strong', text: strong[1] })
      index += strong[0].length
      continue
    }

    const nextIndexes = ['[', '`', 'h', '*']
      .map((token) => source.indexOf(token, index + 1))
      .filter((position) => position > index)
    const nextIndex = nextIndexes.length ? Math.min(...nextIndexes) : source.length
    pushTextSegment(segments, source.slice(index, nextIndex))
    index = nextIndex
  }

  return segments.length ? segments : [{ type: 'text', text: source }]
}

function splitMarkdownTableCells(line) {
  const source = String(line || '').trim()
  const cells = []
  let current = ''
  let escaped = false
  for (const char of source) {
    if (escaped) {
      current = `${current}${char}`
      escaped = false
      continue
    }
    if (char === '\\') {
      escaped = true
      continue
    }
    if (char === '|') {
      cells.push(current.trim())
      current = ''
      continue
    }
    current = `${current}${char}`
  }
  cells.push(current.trim())
  if (source.startsWith('|')) {
    cells.shift()
  }
  if (source.endsWith('|')) {
    cells.pop()
  }
  return cells
}

function parseTableSeparator(line) {
  const cells = splitMarkdownTableCells(line)
  if (cells.length < 2) {
    return null
  }
  const aligns = []
  for (const cell of cells) {
    const value = String(cell || '').trim()
    if (!TABLE_SEPARATOR_CELL_PATTERN.test(value)) {
      return null
    }
    const left = value.startsWith(':')
    const right = value.endsWith(':')
    aligns.push(left && right ? 'center' : right ? 'right' : 'left')
  }
  return aligns
}

function isTableStart(lines, index) {
  if (index + 1 >= lines.length) {
    return false
  }
  const headerCells = splitMarkdownTableCells(lines[index])
  const separatorAligns = parseTableSeparator(lines[index + 1])
  if (!separatorAligns || headerCells.length < 2) {
    return false
  }
  return separatorAligns.length >= Math.min(headerCells.length, 2)
}

function readTableBlock(lines, startIndex) {
  const headers = splitMarkdownTableCells(lines[startIndex])
  const aligns = parseTableSeparator(lines[startIndex + 1]) || []
  const rows = []
  let index = startIndex + 2
  while (index < lines.length) {
    const line = String(lines[index] || '')
    if (!line.trim() || !line.includes('|')) {
      break
    }
    const cells = splitMarkdownTableCells(line)
    if (cells.length < 2) {
      break
    }
    rows.push(cells)
    index += 1
  }
  const columnCount = Math.max(headers.length, aligns.length, ...rows.map((row) => row.length))
  const normalizedHeaders = Array.from({ length: columnCount }, (_, position) => {
    const value = headers[position] || ''
    return { text: value, segments: buildInlineSegments(value) }
  })
  const normalizedRows = rows.map((row) => Array.from({ length: columnCount }, (_, position) => {
    const value = row[position] || ''
    return { text: value, segments: buildInlineSegments(value) }
  }))
  const normalizedAligns = Array.from({ length: columnCount }, (_, position) => aligns[position] || 'left')
  return {
    block: { type: 'table', headers: normalizedHeaders, rows: normalizedRows, aligns: normalizedAligns },
    nextIndex: index,
  }
}

function readCodeBlock(lines, startIndex) {
  const opener = String(lines[startIndex] || '').trim()
  const language = opener.slice(3).trim().replace(/[^\w#+.-]/g, '').slice(0, 32)
  const codeLines = []
  let index = startIndex + 1
  while (index < lines.length) {
    const line = String(lines[index] || '')
    if (line.trim().startsWith('```')) {
      return {
        block: { type: 'code', language, text: codeLines.join('\n') },
        nextIndex: index + 1,
      }
    }
    codeLines.push(line)
    index += 1
  }
  return {
    block: { type: 'code', language, text: codeLines.join('\n') },
    nextIndex: index,
  }
}

function readListBlock(lines, startIndex) {
  const firstMarker = String(lines[startIndex] || '').trim().match(LIST_MARKER_PATTERN)
  const ordered = Boolean(firstMarker?.[1]?.match(/^\d/))
  const items = []
  let index = startIndex
  while (index < lines.length) {
    const line = String(lines[index] || '').trim()
    const marker = line.match(LIST_MARKER_PATTERN)
    if (!marker) {
      break
    }
    const currentOrdered = Boolean(marker[1].match(/^\d/))
    if (currentOrdered !== ordered) {
      break
    }
    const task = marker[2].match(/^\[( |x|X)\]\s+(.+)$/)
    const text = task ? task[2] : marker[2]
    const checked = task ? task[1].toLowerCase() === 'x' : null
    items.push({ text, checked, segments: buildInlineSegments(text) })
    index += 1
  }
  return {
    block: { type: ordered ? 'ordered-list' : 'unordered-list', items },
    nextIndex: index,
  }
}

function readQuoteBlock(lines, startIndex) {
  const quoteLines = []
  let index = startIndex
  while (index < lines.length) {
    const line = String(lines[index] || '')
    if (!line.trim().startsWith('>')) {
      break
    }
    quoteLines.push(line.replace(/^\s*>\s?/, ''))
    index += 1
  }
  const text = quoteLines.join('\n').trim()
  return {
    block: { type: 'quote', text, segments: buildInlineSegments(text) },
    nextIndex: index,
  }
}

function isNextBlockBoundary(lines, index) {
  if (index >= lines.length) {
    return true
  }
  const line = String(lines[index] || '')
  const trimmed = line.trim()
  if (!trimmed) {
    return true
  }
  if (trimmed.startsWith('```') || trimmed.startsWith('>')) {
    return true
  }
  if (HEADING_PATTERN.test(trimmed) || LIST_MARKER_PATTERN.test(trimmed)) {
    return true
  }
  return isTableStart(lines, index)
}

function readParagraphBlock(lines, startIndex) {
  const paragraphLines = []
  let index = startIndex
  while (index < lines.length && !isNextBlockBoundary(lines, index)) {
    paragraphLines.push(String(lines[index] || ''))
    index += 1
  }
  const text = paragraphLines.join('\n').trim()
  return {
    block: { type: 'paragraph', text, segments: buildInlineSegments(text) },
    nextIndex: index,
  }
}

function formatContentBlocks(text, emptyText) {
  const normalized = String(text || '').replace(/\r\n?/g, '\n').trim()
  const source = normalized || String(emptyText || '').trim()
  const lines = source.split('\n')
  const blocks = []
  let index = 0
  while (index < lines.length) {
    const line = String(lines[index] || '')
    const trimmed = line.trim()
    if (!trimmed) {
      index += 1
      continue
    }
    if (trimmed.startsWith('```')) {
      const result = readCodeBlock(lines, index)
      blocks.push(result.block)
      index = result.nextIndex
      continue
    }
    if (isTableStart(lines, index)) {
      const result = readTableBlock(lines, index)
      blocks.push(result.block)
      index = result.nextIndex
      continue
    }
    const heading = trimmed.match(HEADING_PATTERN)
    if (heading) {
      blocks.push({ type: 'heading', level: heading[1].length, text: heading[2], segments: buildInlineSegments(heading[2]) })
      index += 1
      continue
    }
    if (trimmed.startsWith('>')) {
      const result = readQuoteBlock(lines, index)
      blocks.push(result.block)
      index = result.nextIndex
      continue
    }
    if (LIST_MARKER_PATTERN.test(trimmed)) {
      const result = readListBlock(lines, index)
      blocks.push(result.block)
      index = result.nextIndex
      continue
    }
    const result = readParagraphBlock(lines, index)
    if (result.block.text) {
      blocks.push(result.block)
    }
    index = result.nextIndex
  }
  return blocks.length ? blocks : [{ type: 'paragraph', text: source, segments: buildInlineSegments(source) }]
}
</script>

<template>
  <div :class="contentClasses">
    <template v-for="(block, blockIndex) in renderedBlocks" :key="`answer-block-${blockIndex}`">
      <p v-if="block.type === 'paragraph'" class="answer-paragraph">
        <template v-for="(segment, segmentIndex) in block.segments" :key="`answer-paragraph-${blockIndex}-${segmentIndex}`">
          <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
          <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
          <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
          <span v-else>{{ segment.text }}</span>
        </template>
      </p>

      <div v-else-if="block.type === 'heading'" class="answer-heading" :class="`answer-heading-${Math.min(block.level, 6)}`">
        <template v-for="(segment, segmentIndex) in block.segments" :key="`answer-heading-${blockIndex}-${segmentIndex}`">
          <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
          <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
          <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
          <span v-else>{{ segment.text }}</span>
        </template>
      </div>

      <pre v-else-if="block.type === 'code'" class="answer-code-block"><code>{{ block.text }}</code></pre>

      <div v-else-if="block.type === 'table'" class="answer-table-wrap">
        <table class="answer-table">
          <thead>
            <tr>
              <th v-for="(header, columnIndex) in block.headers" :key="`answer-table-head-${blockIndex}-${columnIndex}`" :class="`answer-cell-align-${block.aligns[columnIndex]}`">
                <template v-for="(segment, segmentIndex) in header.segments" :key="`answer-table-head-segment-${blockIndex}-${columnIndex}-${segmentIndex}`">
                  <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
                  <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
                  <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
                  <span v-else>{{ segment.text }}</span>
                </template>
              </th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, rowIndex) in block.rows" :key="`answer-table-row-${blockIndex}-${rowIndex}`">
              <td v-for="(cell, columnIndex) in row" :key="`answer-table-cell-${blockIndex}-${rowIndex}-${columnIndex}`" :class="`answer-cell-align-${block.aligns[columnIndex]}`">
                <template v-for="(segment, segmentIndex) in cell.segments" :key="`answer-table-cell-segment-${blockIndex}-${rowIndex}-${columnIndex}-${segmentIndex}`">
                  <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
                  <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
                  <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
                  <span v-else>{{ segment.text }}</span>
                </template>
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <ol v-else-if="block.type === 'ordered-list'" class="answer-list answer-list-ordered">
        <li v-for="(item, itemIndex) in block.items" :key="`answer-ordered-item-${blockIndex}-${itemIndex}`">
          <template v-for="(segment, segmentIndex) in item.segments" :key="`answer-ordered-segment-${blockIndex}-${itemIndex}-${segmentIndex}`">
            <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
            <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
            <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
            <span v-else>{{ segment.text }}</span>
          </template>
        </li>
      </ol>

      <ul v-else-if="block.type === 'unordered-list'" class="answer-list answer-list-unordered">
        <li v-for="(item, itemIndex) in block.items" :key="`answer-unordered-item-${blockIndex}-${itemIndex}`" :class="{ 'answer-task-item': item.checked !== null, 'answer-task-checked': item.checked === true }">
          <span v-if="item.checked !== null" class="answer-task-box">{{ item.checked ? '✓' : '' }}</span>
          <template v-for="(segment, segmentIndex) in item.segments" :key="`answer-unordered-segment-${blockIndex}-${itemIndex}-${segmentIndex}`">
            <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
            <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
            <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
            <span v-else>{{ segment.text }}</span>
          </template>
        </li>
      </ul>

      <blockquote v-else-if="block.type === 'quote'" class="answer-quote">
        <template v-for="(segment, segmentIndex) in block.segments" :key="`answer-quote-${blockIndex}-${segmentIndex}`">
          <a v-if="segment.type === 'link'" class="answer-link" :href="segment.href" target="_blank" rel="noreferrer noopener">{{ segment.text }}</a>
          <code v-else-if="segment.type === 'code'" class="answer-inline-code">{{ segment.text }}</code>
          <strong v-else-if="segment.type === 'strong'" class="answer-strong">{{ segment.text }}</strong>
          <span v-else>{{ segment.text }}</span>
        </template>
      </blockquote>
    </template>
  </div>
</template>

<style scoped>
.answer-content {
  display: flex;
  flex-direction: column;
  gap: 14px;
  width: 100%;
  min-width: 0;
  color: var(--app-text);
  line-height: 1.78;
  font-size: 15.5px;
}

.answer-content-compact {
  gap: 10px;
  font-size: 14px;
  line-height: 1.7;
}

.answer-paragraph,
.answer-heading,
.answer-quote,
.answer-list,
.answer-code-block {
  margin: 0;
}

.answer-paragraph,
.answer-quote {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.answer-heading {
  color: #f4f1e8;
  font-weight: 700;
  line-height: 1.35;
}

.answer-heading-1,
.answer-heading-2 {
  font-size: 20px;
}

.answer-heading-3,
.answer-heading-4,
.answer-heading-5,
.answer-heading-6 {
  font-size: 16.5px;
}

.answer-link {
  color: var(--app-accent);
  text-decoration: none;
  border-bottom: 1px solid rgba(104, 168, 255, 0.45);
  overflow-wrap: anywhere;
}

.answer-link:hover {
  color: #9ec7ff;
  border-bottom-color: currentColor;
}

.answer-inline-code {
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 5px;
  padding: 1px 5px;
  background: rgba(255, 255, 255, 0.07);
  color: #d8f4ff;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.92em;
}

.answer-strong {
  color: #fff6d7;
  font-weight: 700;
}

.answer-code-block {
  max-width: 100%;
  overflow-x: auto;
  border: 1px solid rgba(255, 255, 255, 0.11);
  border-radius: 8px;
  padding: 12px 14px;
  background: rgba(0, 0, 0, 0.28);
  color: #d8f4ff;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 13.5px;
  line-height: 1.6;
  white-space: pre;
}

.answer-table-wrap {
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 8px;
}

.answer-table {
  width: 100%;
  min-width: 520px;
  border-collapse: collapse;
  background: rgba(255, 255, 255, 0.025);
  font-size: 14px;
  line-height: 1.55;
}

.answer-table th,
.answer-table td {
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
  padding: 9px 11px;
  vertical-align: top;
  overflow-wrap: anywhere;
}

.answer-table th {
  background: rgba(255, 255, 255, 0.07);
  color: #f4f1e8;
  font-weight: 700;
}

.answer-table tbody tr:last-child td {
  border-bottom: 0;
}

.answer-cell-align-left {
  text-align: left;
}

.answer-cell-align-center {
  text-align: center;
}

.answer-cell-align-right {
  text-align: right;
}

.answer-list {
  padding-left: 22px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.answer-list li {
  overflow-wrap: anywhere;
}

.answer-task-item {
  list-style: none;
  margin-left: -20px;
}

.answer-task-box {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 15px;
  height: 15px;
  margin-right: 8px;
  border: 1px solid rgba(255, 255, 255, 0.3);
  border-radius: 3px;
  color: #7fe8c9;
  font-size: 11px;
  line-height: 1;
}

.answer-task-checked {
  color: rgba(244, 241, 232, 0.78);
}

.answer-quote {
  border-left: 3px solid rgba(104, 168, 255, 0.55);
  padding: 8px 0 8px 13px;
  color: rgba(244, 241, 232, 0.82);
  background: rgba(104, 168, 255, 0.06);
}
</style>
