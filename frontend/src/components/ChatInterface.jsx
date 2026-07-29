import React, { useEffect, useRef, useState } from 'react';
import { v4 as uuidv4 } from 'uuid';
import toast from 'react-hot-toast';

import MessageBubble from './MessageBubble';
import ModelSelector from './ModelSelector';
import ProcessIndicator from './ProcessIndicator';
import ReconciliationModal from './ReconciliationModal';
import DocumentUploadModal from './DocumentUploadModal';
import { useChat } from '../hooks/useChat';
import { handleAPIError } from '../services/api';
import { Send, Loader2, AlertCircle, RefreshCw, Calculator, FileText } from 'lucide-react';

const ChatInterface = () => {
  const {
    sessionId,
    currentModel,
    setCurrentModel,
    connectionStatus,
    createSession,
    sendMessage: sendChatMessage,
  } = useChat();

  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isInitializing, setIsInitializing] = useState(true);
  const [error, setError] = useState(null);

  const [showReconciliationModal, setShowReconciliationModal] = useState(false);
  const [showDocumentUploadModal, setShowDocumentUploadModal] = useState(false);

  const [processSteps, setProcessSteps] = useState([]);
  const [processingTime, setProcessingTime] = useState(null);
  const [useHybridSearch, setUseHybridSearch] = useState(false);

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    initializeSession();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const initializeSession = async () => {
    try {
      setIsInitializing(true);
      setError(null);
      await createSession();
      addSystemMessage(
        "Welcome! I'm your invoice reconciliation assistant. You can upload Excel or CSV " +
          'files and ask me questions about invoice data.',
      );
    } catch (err) {
      console.error('Failed to initialize session:', err);
      setError(handleAPIError(err));
      toast.error('Failed to start chat session');
    } finally {
      setIsInitializing(false);
    }
  };

  const addSystemMessage = (content, type = 'info', metadata = null) => {
    setMessages((prev) => [
      ...prev,
      { id: uuidv4(), role: 'system', content, timestamp: new Date(), type, metadata },
    ]);
  };

  const sendMessage = async () => {
    if (!inputMessage.trim() || isLoading || !sessionId) return;

    const messageContent = inputMessage.trim();
    setInputMessage('');
    setIsLoading(true);
    setProcessSteps([{ step: 'query_analysis', name: 'Processing...', status: 'in_progress' }]);
    setProcessingTime(null);

    const userMessage = {
      id: uuidv4(),
      role: 'user',
      content: messageContent,
      timestamp: new Date(),
      local: true,
    };
    setMessages((prev) => [...prev, userMessage]);

    try {
      // v02 typed ChatResponse: { message, model_used, tool_calls, citations,
      //   process_steps, confidence, processing_time_ms }
      const data = await sendChatMessage(messageContent, { useHybridSearch });

      const assistantMessage = {
        id: data.message.id,
        role: 'assistant',
        content: data.message.content,
        timestamp: new Date(data.message.created_at),
        metadata: data.message.metadata,
        toolCalls: data.tool_calls,
        citations: data.citations,
        processSteps: data.process_steps,
        modelUsed: data.model_used,
        confidence: data.confidence,
        processingTimeMs: data.processing_time_ms,
      };

      setMessages((prev) => [
        ...prev.filter((m) => m.id !== userMessage.id),
        { ...userMessage, local: false },
        assistantMessage,
      ]);
      setProcessingTime(Math.round(data.processing_time_ms ?? 0));
    } catch (err) {
      console.error('Failed to send message:', err);
      setMessages((prev) => prev.filter((m) => m.id !== userMessage.id));
      const errorMsg = handleAPIError(err);
      toast.error(`Failed to send message: ${errorMsg}`);
      addSystemMessage(`Error: ${errorMsg}`, 'error');
    } finally {
      setIsLoading(false);
      setProcessSteps([]);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  };

  const retryConnection = () => {
    setError(null);
    initializeSession();
  };

  const clearChat = () => {
    if (window.confirm('Are you sure you want to clear the chat history?')) {
      setMessages([]);
      addSystemMessage('Chat cleared. How can I help you with invoice reconciliation?');
    }
  };

  const handleReconciliationSuccess = (report, invoiceId, fileName, processingTimeMs) => {
    addSystemMessage(
      formatReconciliationReport(report, invoiceId, fileName),
      'reconciliation',
      { report, invoiceId, fileName, processingTimeMs },
    );
    toast.success(`Reconciliation completed for ${invoiceId}`);
  };

  const handleDocumentUploadSuccess = (results, processingTimeMs) => {
    addSystemMessage(formatDocumentUploadReport(results), 'document_upload', {
      results,
      processingTimeMs,
    });
    toast.success(
      `Successfully processed ${results.success_count} document${
        results.success_count !== 1 ? 's' : ''
      } and created ${results.total_chunks_created} embeddings`,
    );
  };

  const formatReconciliationReport = (report, invoiceId, fileName) => {
    // v02 report: counts (not issues), summary, status, analysis
    const { summary, counts, status, analysis } = report;

    return `## 📊 Reconciliation Report

**Invoice ID:** ${invoiceId}
**File:** ${fileName}
**Status:** ${status === 'MATCH' ? '✅ MATCH' : '❌ MISMATCH'}

### Financial Summary
- **Excel Total:** $${summary.excel_total.toLocaleString()}
- **System Total:** $${summary.system_total.toLocaleString()}
- **Difference:** $${Math.abs(summary.difference).toLocaleString()} ${
      summary.difference !== 0 ? (summary.difference > 0 ? '(Excel higher)' : '(System higher)') : ''
    }

### Issues Found
- **Missing Tracking:** ${counts.missing_tracking} entries
- **Duplicate Tracking:** ${counts.duplicate_tracking} entries
- **Mismatched Lines:** ${counts.mismatched_invoicelines} entries
- **Failed Lines:** ${counts.failed_invoicelines} entries

### Analysis
${analysis || '_No analysis (totals matched)._'}

---
*Reconciliation completed at ${new Date().toLocaleString()}*`;
  };

  const formatDocumentUploadReport = (results) => {
    const {
      total_files,
      success_count,
      failure_count,
      total_chunks_created,
      processed_documents,
      failed_documents,
    } = results;

    return `## 📄 Document Upload Report

**Total Files:** ${total_files}
**Successfully Processed:** ${success_count}
**Failed:** ${failure_count}
**Total Embeddings Created:** ${total_chunks_created}

### Successfully Processed Documents
${processed_documents.map((doc) => `- **${doc.filename}** - ${doc.chunks_created} chunks created`).join('\n')}

${
  failed_documents && failed_documents.length > 0
    ? `### Failed Documents
${failed_documents.map((doc) => `- **${doc.filename}** - Error: ${doc.error}`).join('\n')}`
    : ''
}

### What this means:
The uploaded documents have been converted into ${total_chunks_created} searchable embeddings, now available as business-rule context during invoice reconciliation.

---
*Uploaded on ${new Date().toLocaleString()}*`;
  };

  if (isInitializing) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-center">
          <Loader2 className="w-8 h-8 animate-spin mx-auto mb-4 text-primary-600" />
          <p className="text-gray-600">Initializing chat session...</p>
        </div>
      </div>
    );
  }

  if (error && !sessionId) {
    return (
      <div className="flex items-center justify-center h-96">
        <div className="text-center max-w-md">
          <AlertCircle className="w-12 h-12 mx-auto mb-4 text-error-500" />
          <h3 className="text-lg font-semibold text-gray-900 mb-2">Connection Error</h3>
          <p className="text-gray-600 mb-4">{error}</p>
          <button onClick={retryConnection} className="btn-primary">
            <RefreshCw className="w-4 h-4 mr-2" />
            Retry Connection
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-[calc(100vh-7rem)] w-full">
      {/* Header */}
      <div className="flex items-center justify-between p-4 border-b border-gray-200 bg-white rounded-t-lg">
        <div className="flex items-center space-x-4">
          <ModelSelector
            sessionId={sessionId}
            currentModel={currentModel}
            onModelChange={setCurrentModel}
          />
          {processingTime && (
            <div className="text-sm text-gray-500">Last response: {processingTime}ms</div>
          )}
        </div>

        <div className="flex items-center space-x-4">
          <button
            onClick={() => setShowReconciliationModal(true)}
            className="btn-primary flex items-center space-x-2"
            disabled={isLoading || isInitializing}
            title="Run end-to-end invoice reconciliation"
          >
            <Calculator className="w-4 h-4" />
            <span>Run Reconciliation</span>
          </button>

          <button
            onClick={() => setShowDocumentUploadModal(true)}
            className="btn-secondary flex items-center space-x-2"
            disabled={isLoading || isInitializing}
            title="Upload documents to knowledge base"
          >
            <FileText className="w-4 h-4" />
            <span>Add Documents</span>
          </button>

          {/* Hybrid search toggle */}
          <div className="flex items-center space-x-2">
            <span className="text-sm text-gray-600 whitespace-nowrap">
              {useHybridSearch ? 'Hybrid (RRF)' : 'Normal Search'}
            </span>
            <button
              role="switch"
              aria-checked={useHybridSearch}
              onClick={() => setUseHybridSearch((v) => !v)}
              className={`relative inline-flex h-5 w-9 items-center rounded-full transition-colors focus:outline-none ${
                useHybridSearch ? 'bg-indigo-600' : 'bg-gray-300'
              }`}
              title="Toggle Hybrid Search (dense + BM25 + RRF)"
            >
              <span
                className={`inline-block h-3 w-3 transform rounded-full bg-white transition-transform ${
                  useHybridSearch ? 'translate-x-5' : 'translate-x-1'
                }`}
              />
            </button>
          </div>

          <div className="flex items-center space-x-2">
            <div
              className={`w-2 h-2 rounded-full ${
                connectionStatus === 'connected'
                  ? 'bg-success-400'
                  : connectionStatus === 'connecting'
                    ? 'bg-warning-400'
                    : 'bg-error-400'
              }`}
            />
            <span className="text-sm text-gray-600 capitalize">{connectionStatus}</span>
          </div>

          <button
            onClick={clearChat}
            className="text-sm text-gray-500 hover:text-gray-700"
            disabled={messages.length === 0}
          >
            Clear Chat
          </button>
        </div>
      </div>

      {/* Process indicator (in-flight placeholder; per-step details arrive with the response) */}
      {processSteps.length > 0 && <ProcessIndicator steps={processSteps} />}

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 bg-white chat-messages">
        {messages.map((message) => (
          <MessageBubble key={message.id} message={message} />
        ))}

        {isLoading && (
          <div className="flex justify-start">
            <div className="message-assistant flex items-center space-x-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Thinking...</span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input */}
      <div className="p-4 border-t border-gray-200 bg-white rounded-b-lg">
        <div className="flex space-x-3">
          <div className="flex-1">
            <textarea
              ref={inputRef}
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              onKeyPress={handleKeyPress}
              placeholder="Ask me about invoice reconciliation, upload files, or request analysis..."
              className="input resize-none"
              rows={1}
              style={{ minHeight: '2.5rem', maxHeight: '8rem' }}
              disabled={isLoading || !sessionId}
            />
          </div>

          <button
            onClick={sendMessage}
            disabled={!inputMessage.trim() || isLoading || !sessionId}
            className="btn-primary px-4 py-2 flex items-center justify-center"
            style={{ minHeight: '2.5rem' }}
          >
            {isLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          </button>
        </div>

        <div className="mt-2 text-xs text-gray-500">
          Press Enter to send, Shift+Enter for new line
        </div>
      </div>

      <ReconciliationModal
        isOpen={showReconciliationModal}
        onClose={() => setShowReconciliationModal(false)}
        onSuccess={handleReconciliationSuccess}
        useHybridSearch={useHybridSearch}
      />

      <DocumentUploadModal
        isOpen={showDocumentUploadModal}
        onClose={() => setShowDocumentUploadModal(false)}
        onSuccess={handleDocumentUploadSuccess}
      />
    </div>
  );
};

export default ChatInterface;
