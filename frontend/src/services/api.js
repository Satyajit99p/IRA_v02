import axios from 'axios';

// Vite env (no CRA load-env.js needed); the dev server also proxies /api -> :8000.
const API_BASE_URL = import.meta.env.VITE_API_URL || '/api/v1';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: { 'Content-Type': 'application/json' },
});

api.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error.response) {
      console.error(`API Error ${error.response.status}:`, error.response.data);
    } else if (error.request) {
      console.error('No response received - possible network issue:', error.request);
    } else {
      console.error('Request setup error:', error.message);
    }
    return Promise.reject(error);
  },
);

// Normalized error message for toasts
export const handleAPIError = (error) => {
  if (error.response?.data?.detail) {
    const detail = error.response.data.detail;
    return typeof detail === 'string' ? detail : JSON.stringify(detail);
  }
  if (error.response?.data?.error) return error.response.data.error;
  if (error.message) return error.message;
  return 'Unknown error';
};

// Session API
export const sessionAPI = {
  create: (data) => api.post('/chat/sessions', data),
  get: (sessionId) => api.get(`/chat/sessions/${sessionId}`),
  update: (sessionId, data) => api.put(`/chat/sessions/${sessionId}`, data),
};

// Message API — v02 returns a typed ChatResponse:
// { message: {...}, model_used, tool_calls, citations, process_steps,
//   confidence, processing_time_ms }
export const messageAPI = {
  send: (sessionId, content, metadata = null, useHybridSearch = false) =>
    api.post(
      `/chat/sessions/${sessionId}/messages`,
      { content, metadata, use_hybrid_search: useHybridSearch },
      { timeout: 120000 },
    ),
  list: (sessionId, limit = 50, offset = 0) =>
    api.get(`/chat/sessions/${sessionId}/messages`, { params: { limit, offset } }),
};

// File API
export const fileAPI = {
  upload: (sessionId, file, onProgress = null) => {
    const formData = new FormData();
    formData.append('file', file);
    return api.post(`/files/upload/${sessionId}`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (progressEvent) => {
        if (onProgress && progressEvent.total) {
          onProgress(Math.round((progressEvent.loaded / progressEvent.total) * 100));
        }
      },
    });
  },
  list: (sessionId) => api.get(`/files/${sessionId}`),
};

// Model API
export const modelAPI = {
  list: () => api.get('/models'),
  select: (sessionId, modelName, provider) =>
    api.post(`/models/select/${sessionId}`, { model_name: modelName, provider }),
  checkHealth: () => api.get('/models/health'),
};

// Reconciliation API (v01-compatible envelope: success/report/error/processing_time_ms)
export const reconciliationAPI = {
  run: (invoiceId, file, onProgress = null, useHybridSearch = false) => {
    const formData = new FormData();
    formData.append('invoice_id', invoiceId);
    formData.append('file', file);
    formData.append('use_hybrid_search', useHybridSearch);
    return api.post('/reconciliation/run', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 120000,
      onUploadProgress: (progressEvent) => {
        if (onProgress && progressEvent.total) {
          onProgress(Math.round((progressEvent.loaded / progressEvent.total) * 100));
        }
      },
    });
  },
};

// Documents API — v02 upload takes ONE file per request and returns an
// UploadResult; uploadMany() aggregates sequential uploads into the
// v01-style results shape the UI report expects.
export const documentsAPI = {
  uploadOne: (file) => {
    const formData = new FormData();
    formData.append('file', file);
    return api.post('/documents/upload', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 120000,
    });
  },

  uploadMany: async (files, onProgress = null) => {
    const processed = [];
    const failed = [];
    let totalChunks = 0;

    for (let i = 0; i < files.length; i += 1) {
      const file = files[i];
      try {
        const response = await documentsAPI.uploadOne(file);
        const result = response.data; // UploadResult
        processed.push({
          filename: result.document.filename,
          chunks_created: result.chunks_embedded,
          status: 'success',
          warnings: result.warnings || [],
        });
        totalChunks += result.chunks_embedded;
      } catch (error) {
        failed.push({
          filename: file.name,
          error: handleAPIError(error),
          status: 'failed',
        });
      }
      if (onProgress) onProgress(Math.round(((i + 1) / files.length) * 100));
    }

    return {
      total_files: files.length,
      success_count: processed.length,
      failure_count: failed.length,
      total_chunks_created: totalChunks,
      processed_documents: processed,
      failed_documents: failed,
    };
  },

  list: () => api.get('/documents'),
  remove: (sourceFile) => api.delete(`/documents/${encodeURIComponent(sourceFile)}`),
};

export default api;
