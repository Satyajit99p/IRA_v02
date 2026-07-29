import React, { useState } from 'react';
import toast from 'react-hot-toast';
import { FileSpreadsheet, Loader2, Upload, X } from 'lucide-react';

import { fileAPI, handleAPIError } from '../services/api';

/**
 * Single-file vendor invoice upload (v01's simplified selector, kept for the
 * session-file flow). Accepts .xlsx / .xls / .csv, uploads to the session.
 */
const FileUpload = ({ sessionId, onUploaded }) => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [progress, setProgress] = useState(0);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const allowed = ['.xlsx', '.xls', '.csv'];
    const extension = `.${file.name.split('.').pop().toLowerCase()}`;
    if (!allowed.includes(extension)) {
      toast.error(`Only ${allowed.join(', ')} files are supported`);
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      toast.error('File size exceeds 10MB limit');
      return;
    }
    setSelectedFile(file);
  };

  const handleUpload = async () => {
    if (!selectedFile || !sessionId) return;

    setIsUploading(true);
    setProgress(0);
    try {
      const response = await fileAPI.upload(sessionId, selectedFile, setProgress);
      toast.success(`File "${selectedFile.name}" uploaded`);
      onUploaded?.(response.data);
      setSelectedFile(null);
    } catch (error) {
      toast.error(`Upload failed: ${handleAPIError(error)}`);
    } finally {
      setIsUploading(false);
      setProgress(0);
    }
  };

  return (
    <div className="p-3 border-b border-gray-200 bg-white">
      <div className="flex items-center space-x-3">
        <label className="btn-secondary cursor-pointer flex items-center space-x-2">
          <Upload className="w-4 h-4" />
          <span>Select Invoice File</span>
          <input
            type="file"
            accept=".xlsx,.xls,.csv"
            onChange={handleFileChange}
            className="hidden"
            disabled={isUploading}
          />
        </label>

        {selectedFile && (
          <div className="flex items-center space-x-2 text-sm text-gray-700">
            <FileSpreadsheet className="w-4 h-4 text-green-500" />
            <span className="truncate max-w-48">{selectedFile.name}</span>
            {!isUploading && (
              <button
                onClick={() => setSelectedFile(null)}
                className="text-gray-400 hover:text-gray-600"
              >
                <X className="w-4 h-4" />
              </button>
            )}
            <button
              onClick={handleUpload}
              disabled={isUploading}
              className="btn-primary px-3 py-1 text-xs"
            >
              {isUploading ? (
                <span className="flex items-center space-x-1">
                  <Loader2 className="w-3 h-3 animate-spin" />
                  <span>{progress}%</span>
                </span>
              ) : (
                'Upload'
              )}
            </button>
          </div>
        )}
      </div>
    </div>
  );
};

export default FileUpload;
