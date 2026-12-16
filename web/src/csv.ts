function csvCell(value: string | number): string {
  const raw = String(value)
  // Quoting protects delimiters, but spreadsheets can still evaluate quoted formulas.
  const unsafe = /^[\t\r\n]|^[\s\p{Cc}\p{Cf}]*[=+@\-＝＋＠－]/u.test(raw)
  return '"' + (unsafe ? "'" : '') + raw.replaceAll('"', '""') + '"'
}

export function csv(rows: (string | number)[][]) {
  return rows.map(row => row.map(csvCell).join(',')).join('\r\n') + '\r\n'
}

export function downloadCsv(name: string, rows: (string | number)[][]) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\uFEFF', csv(rows)], {type:'text/csv;charset=utf-8'}))
  link.download = 'Readily-' + name + '.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href), 1000)
}
