import React, { useState } from 'react';
import { useDropzone } from 'react-dropzone';
import toast from 'react-hot-toast';
import { X, Upload, FileText, Loader2, AlertCircle } from 'lucide-react';

import { documentsAPI, handleAPIError } from '../services/api';

const DocumentUploadModal = ({ isOpen, onClose, onSuccess }) => {
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [errors, setErrors] = useState({});

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: {
      'application/pdf': ['.pdf'],
      'text/plain': ['.txt'],
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
    },
    maxFiles: 10,
    maxSize: 10 * 1024 * 1024,
    onDrop: (acceptedFiles, rejectedFiles) => {
      rejectedFiles.forEach((rejection) => {
        if (rejection.errors.some((e) => e.code === 'file-too-large')) {
          toast.error(`File "${rejection.file.name}" is too large (max 10MB)`);
        } else if (rejection.errors.some((e) => e.code === 'file-invalid-type')) {
          toast.error(`File "${rejection.file.name}" has unsupported type`);
        } else if (rejection.errors.some((e) => e.code === 'too-many-files')) {
          toast.error('Too many files selected (max 10 files)');
        } else {
          toast.error(`Invalid file: "${rejection.file.name}"`);
        }
      });

      if (acceptedFiles.length > 0) {
        setSelectedFiles((prev) => [...prev, ...acceptedFiles]);
        setErrors((prev) => ({ ...prev, files: null }));
      }
    },
  });

  const validateForm = () => {
    const newErrors = {};
    if (selectedFiles.length === 0) {
      newErrors.files = 'At least one document is required';
    }
    setErrors(newErrors);
    return Object.keys(newErrors).length === 0;
  };

  const handleSubmit = async () => {
    if (!validateForm()) return;

    setIsLoading(true);
    setUploadProgress(0);
    const uploadStartTime = Date.now();

    try {
      // v02 uploads files sequentially and aggregates a v01-style results object
      const results = await documentsAPI.uploadMany(selectedFiles, setUploadProgress);

      if (results.failure_count === 0) {
        toast.success(
          `Successfully processed ${results.success_count} documents and created ` +
            `${results.total_chunks_created} embeddings!`,
        );
      } else {
        toast.success(`Processed ${results.success_count} of ${results.total_files} documents`);
        toast.error(`${results.failure_count} documents failed to process`);
      }

      onSuccess?.(results, Date.now() - uploadStartTime);
      handleClose(true);
    } catch (error) {
      toast.error(`Document upload failed: ${handleAPIError(error)}`);
    } finally {
      setIsLoading(false);
      setUploadProgress(0);
    }
  };

  const handleClose = (force = false) => {
    if (isLoading && !force) return;
    setSelectedFiles([]);
    setUploadProgress(0);
    setErrors({});
    onClose();
  };

  const removeFile = (indexToRemove) => {
    setSelectedFiles((prev) => prev.filter((_, index) => index !== indexToRemove));
    setErrors((prev) => ({ ...prev, files: null }));
  };

  const getFileIcon = (fileName) => {
    const ext = fileName.split('.').pop().toLowerCase();
    switch (ext) {
      case 'pdf':
        return <FileText className="w-6 h-6 text-red-500" />;
      case 'txt':
        return <FileText className="w-6 h-6 text-blue-500" />;
      case 'docx':
        return <FileText className="w-6 h-6 text-blue-600" />;
      default:
        return <FileText className="w-6 h-6 text-gray-500" />;
    }
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black bg-opacity-50">
      <div className="bg-white rounded-lg shadow-xl w-full max-w-lg mx-4 max-h-[85vh] flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b border-gray-200">
          <h2 className="text-lg font-semibold text-gray-900">Add Documents to Knowledge Base</h2>
          <button
            onClick={() => handleClose()}
            disabled={isLoading}
            className="p-1 text-gray-400 hover:text-gray-600 disabled:opacity-50"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Content */}
        <div className="p-6 space-y-4 overflow-y-auto">
          <div
            {...getRootProps()}
            className={`border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-colors ${
              isDragActive
                ? 'border-primary-500 bg-primary-50'
                : errors.files
                  ? 'border-red-500 bg-red-50'
                  : 'border-gray-300 hover:border-gray-400'
            } ${isLoading ? 'pointer-events-none opacity-50' : ''}`}
          >
            <input {...getInputProps()} />
            <Upload className="w-8 h-8 mx-auto mb-2 text-gray-400" />
            <p className="text-sm text-gray-600">
              {isDragActive ? (
                'Drop your documents here'
              ) : (
                <>
                  Drag &amp; drop business-rule documents here, or{' '}
                  <span className="text-primary-600 font-medium">click to browse</span>
                </>
              )}
            </p>
            <p className="text-xs text-gray-500 mt-1">
              Supports .pdf, .docx and .txt files (max 10MB each, up to 10 files)
            </p>
          </div>

          {errors.files && (
            <p className="text-sm text-red-600 flex items-center">
              <AlertCircle className="w-4 h-4 mr-1" />
              {errors.files}
            </p>
          )}

          {/* Selected files */}
          {selectedFiles.length > 0 && (
            <div className="space-y-2">
              <div className="text-xs font-medium text-gray-500 uppercase tracking-wide">
                Selected Documents ({selectedFiles.length})
              </div>
              {selectedFiles.map((file, index) => (
                <div
                  key={`${file.name}-${index}`}
                  className="flex items-center justify-between border border-gray-200 rounded-lg p-3"
                >
                  <div className="flex items-center space-x-3 min-w-0">
                    {getFileIcon(file.name)}
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-gray-900 truncate">{file.name}</p>
                      <p className="text-xs text-gray-500">
                        {(file.size / 1024 / 1024).toFixed(2)} MB
                      </p>
                    </div>
                  </div>
                  {!isLoading && (
                    <button
                      onClick={() => removeFile(index)}
                      className="p-1 text-gray-400 hover:text-gray-600"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          {/* Upload progress */}
          {isLoading && (
            <div>
              <div className="flex justify-between text-xs text-gray-600 mb-1">
                <span>Processing documents...</span>
                <span>{uploadProgress}%</span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-1.5">
                <div
                  className="bg-primary-600 h-1.5 rounded-full transition-all duration-300"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex justify-end space-x-3 p-6 border-t border-gray-200">
          <button onClick={() => handleClose()} disabled={isLoading} className="btn-secondary">
            Cancel
          </button>
          <button
            onClick={handleSubmit}
            disabled={isLoading || selectedFiles.length === 0}
            className="btn-primary flex items-center space-x-2"
          >
            {isLoading && <Loader2 className="w-4 h-4 animate-spin" />}
            <span>{isLoading ? 'Processing...' : 'Upload & Embed'}</span>
          </button>
        </div>
      </div>
    </div>
  );
};

export default DocumentUploadModal;
