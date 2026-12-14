export type DatePilotRow = {
  caseId: string;
  mode: 'on' | 'off';
  extractionMs: number;
  reviewMs: number;
  totalMs: number;
  suggested: boolean;
  edited: boolean;
  exportedDate: string | null;
};

export function datePilotCsv(rows: DatePilotRow[]) {
  return [
    'case_id,mode,extraction_ms,review_ms,total_ms,suggested,edited,exported_date',
    ...rows.map(row => [row.caseId, row.mode, row.extractionMs, row.reviewMs, row.totalMs,
      Number(row.suggested), Number(row.edited), row.exportedDate ?? ''].join(',')),
  ].join('\n') + '\n';
}
