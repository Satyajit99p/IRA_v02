import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { format } from 'date-fns';
import {
  User,
  Bot,
  Info,
  AlertTriangle,
  CheckCircle,
  Clock,
  ChevronDown,
  ChevronRight,
  Calculator,
  FileText,
  BookOpen,
  TrendingUp,
} from 'lucide-react';

const markdownComponents = {
  code: ({ inline, children, ...props }) =>
    inline ? (
      <code className="bg-gray-100 text-gray-800 px-1 py-0.5 rounded text-sm font-mono" {...props}>
        {children}
      </code>
    ) : (
      <pre className="bg-gray-100 text-gray-800 p-3 rounded-lg overflow-x-auto text-sm font-mono">
        <code {...props}>{children}</code>
      </pre>
    ),
  a: ({ href, children }) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="text-primary-600 hover:text-primary-800 underline"
    >
      {children}
    </a>
  ),
};

const MessageBubble = ({ message }) => {
  const [showDetails, setShowDetails] = useState(false);
  const [showCitations, setShowCitations] = useState(false);
  const [showVendorStats, setShowVendorStats] = useState(false);

  const formatTimestamp = (timestamp) => format(new Date(timestamp), 'HH:mm');

  const renderMessageIcon = () => {
    switch (message.role) {
      case 'user':
        return <User className="w-4 h-4" />;
      case 'assistant':
        return <Bot className="w-4 h-4" />;
      case 'system':
        if (message.type === 'error') return <AlertTriangle className="w-4 h-4" />;
        if (message.type === 'success') return <CheckCircle className="w-4 h-4" />;
        return <Info className="w-4 h-4" />;
      default:
        return <Info className="w-4 h-4" />;
    }
  };

  // RAG source citations (v02: first-class Citation objects, 0-100 relevance)
  const renderCitations = () => {
    if (!message.citations || message.citations.length === 0) return null;

    return (
      <div className="mt-3">
        <button
          onClick={() => setShowCitations(!showCitations)}
          className="flex items-center space-x-1 text-xs text-indigo-600 hover:text-indigo-800 font-medium"
          title="View retrieved source documents"
        >
          <BookOpen className="w-3 h-3" />
          <span>
            {showCitations ? 'Hide Sources' : `Sources (${message.citations.length})`}
          </span>
        </button>

        {showCitations && (
          <div className="mt-2 space-y-2">
            {message.citations.map((citation, i) => (
              <div
                key={i}
                className="p-2 bg-indigo-50 border border-indigo-200 rounded-md text-xs text-gray-700"
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="text-indigo-600 font-semibold">
                    {citation.source} · chunk {citation.chunk_index}
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded font-medium ${
                      citation.relevance >= 66
                        ? 'bg-green-100 text-green-700'
                        : citation.relevance >= 33
                          ? 'bg-yellow-100 text-yellow-700'
                          : 'bg-gray-100 text-gray-600'
                    }`}
                    title="Normalized relevance score"
                  >
                    {Math.round(citation.relevance)}% relevant
                  </span>
                </div>
                <div className="whitespace-pre-wrap leading-relaxed max-h-32 overflow-y-auto">
                  {citation.text}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  const renderToolCalls = () => {
    if (!message.toolCalls || message.toolCalls.length === 0) return null;

    return (
      <div className="mt-3 space-y-2">
        <div className="text-xs font-medium text-gray-500 uppercase tracking-wide">Tools Used</div>
        {message.toolCalls.map((tool, index) => (
          <div key={index} className="bg-gray-50 rounded p-2 text-sm">
            <div className="flex items-center justify-between">
              <span className="font-mono text-primary-600">{tool.name}</span>
              {tool.duration_ms != null && (
                <span className="text-gray-500 text-xs">{Math.round(tool.duration_ms)}ms</span>
              )}
            </div>

            {tool.error && <div className="mt-1 text-error-600 text-xs">Error: {tool.error}</div>}

            {showDetails && tool.arguments && Object.keys(tool.arguments).length > 0 && (
              <div className="mt-2">
                <div className="text-xs text-gray-500 mb-1">Arguments:</div>
                <pre className="text-xs bg-white p-1 rounded border overflow-x-auto">
                  {JSON.stringify(tool.arguments, null, 2)}
                </pre>
              </div>
            )}
          </div>
        ))}
      </div>
    );
  };

  // Per-step response timing panel (v02: process_steps carry duration_ms)
  const renderTimingPanel = () => {
    if (!showDetails || !message.processSteps || message.processSteps.length === 0) return null;

    return (
      <div className="mt-3 pt-3 border-t border-gray-200">
        <div className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-2">
          Process Details
        </div>
        <div className="space-y-1">
          {message.processSteps.map((step, i) => (
            <div key={i} className="flex items-center justify-between text-xs">
              <span className="flex items-center space-x-1.5 text-gray-600">
                <Clock className="w-3 h-3 text-gray-400" />
                <span className="capitalize">{step.step.replace(/_/g, ' ')}</span>
              </span>
              <span className="font-mono text-gray-500">
                {step.duration_ms != null ? `${Math.round(step.duration_ms)}ms` : step.status}
              </span>
            </div>
          ))}
          {message.processingTimeMs != null && (
            <div className="flex items-center justify-between text-xs font-medium border-t border-gray-100 pt-1 mt-1">
              <span className="text-gray-700">Total</span>
              <span className="font-mono text-gray-700">
                {Math.round(message.processingTimeMs)}ms
              </span>
            </div>
          )}
        </div>
      </div>
    );
  };

  const renderMetadata = () => {
    if (!showDetails) return null;
    if (!message.confidence && !message.modelUsed && !message.processingTimeMs) return null;

    return (
      <div className="mt-3 pt-3 border-t border-gray-200 space-y-2">
        <div className="text-xs font-medium text-gray-500 uppercase tracking-wide">Details</div>
        <div className="grid grid-cols-2 gap-2 text-xs">
          {message.modelUsed && (
            <div>
              <span className="text-gray-500">Model:</span>
              <span className="ml-1 font-mono">{message.modelUsed}</span>
            </div>
          )}
          {message.confidence != null && (
            <div>
              <span className="text-gray-500">Confidence:</span>
              <span className="ml-1">{Math.round(message.confidence * 100)}%</span>
            </div>
          )}
          {message.processingTimeMs != null && (
            <div>
              <span className="text-gray-500">Processing:</span>
              <span className="ml-1">{Math.round(message.processingTimeMs)}ms</span>
            </div>
          )}
          {message.timestamp && (
            <div>
              <span className="text-gray-500">Time:</span>
              <span className="ml-1">{formatTimestamp(message.timestamp)}</span>
            </div>
          )}
        </div>
      </div>
    );
  };

  const hasDetails =
    message.toolCalls?.length > 0 ||
    message.processSteps?.length > 0 ||
    message.confidence != null ||
    message.modelUsed;

  // User message
  if (message.role === 'user') {
    return (
      <div className="flex justify-end">
        <div className="message-user relative group">
          <div className="flex items-start space-x-2">
            <div className="flex-1">
              <div className="whitespace-pre-wrap break-words">{message.content}</div>
            </div>
            <div className="flex-shrink-0">{renderMessageIcon()}</div>
          </div>
          {message.local && (
            <div className="absolute -top-1 -right-1">
              <div className="w-2 h-2 bg-warning-400 rounded-full animate-pulse" />
            </div>
          )}
          <div className="text-xs text-blue-200 mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
            {formatTimestamp(message.timestamp)}
          </div>
        </div>
      </div>
    );
  }

  // Assistant message
  if (message.role === 'assistant') {
    return (
      <div className="flex justify-start">
        <div className="message-assistant relative group max-w-full">
          <div className="flex items-start space-x-2">
            <div className="flex-shrink-0 mt-1">{renderMessageIcon()}</div>
            <div className="flex-1 min-w-0">
              <div className="markdown-content">
                <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
                  {message.content}
                </ReactMarkdown>
              </div>

              {renderCitations()}
              {renderToolCalls()}
              {renderTimingPanel()}
              {renderMetadata()}
            </div>
          </div>

          {hasDetails && (
            <button
              onClick={() => setShowDetails(!showDetails)}
              className="absolute -bottom-1 -right-1 p-1 bg-white border border-gray-200 rounded-full shadow-sm hover:bg-gray-50 opacity-0 group-hover:opacity-100 transition-opacity"
              title={showDetails ? 'Hide details' : 'Show details'}
            >
              {showDetails ? (
                <ChevronDown className="w-3 h-3 text-gray-500" />
              ) : (
                <ChevronRight className="w-3 h-3 text-gray-500" />
              )}
            </button>
          )}

          <div className="text-xs text-gray-400 mt-1 opacity-0 group-hover:opacity-100 transition-opacity">
            {formatTimestamp(message.timestamp)}
          </div>
        </div>
      </div>
    );
  }

  // Reconciliation / Document Upload report card
  if (
    message.role === 'system' &&
    (message.type === 'reconciliation' || message.type === 'document_upload')
  ) {
    const isRecon = message.type === 'reconciliation';
    const headerBg = isRecon ? 'bg-green-50 border-green-200' : 'bg-blue-50 border-blue-200';
    const iconColor = isRecon ? 'text-green-600' : 'text-blue-600';
    const Icon = isRecon ? Calculator : FileText;
    const title = isRecon ? 'Reconciliation Report' : 'Document Upload Report';
    const processingTimeMs = message.metadata?.processingTimeMs;
    const vendorStats = isRecon ? message.metadata?.report?.vendor_stats : null;

    const maxVolume =
      vendorStats?.length > 0
        ? vendorStats.reduce((a, b) => (a.parcel_count > b.parcel_count ? a : b))
        : null;
    const maxAmount =
      vendorStats?.length > 0
        ? vendorStats.reduce((a, b) => (a.total_amount > b.total_amount ? a : b))
        : null;

    return (
      <div className="flex justify-start w-full">
        <div className="w-full max-w-3xl rounded-lg border border-gray-200 shadow-sm bg-white overflow-hidden">
          <div className={`flex items-center justify-between px-4 py-2.5 border-b ${headerBg}`}>
            <div className="flex items-center space-x-2">
              <Icon className={`w-4 h-4 ${iconColor}`} />
              <span className={`text-sm font-semibold ${iconColor}`}>{title}</span>
            </div>
            <div className="flex items-center space-x-3 text-xs text-gray-500">
              {processingTimeMs != null && (
                <span className="bg-white border border-gray-200 rounded px-2 py-0.5 font-mono">
                  {processingTimeMs.toLocaleString()} ms
                </span>
              )}
              <span>{formatTimestamp(message.timestamp)}</span>
            </div>
          </div>
          <div className="p-4 markdown-content">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
              {message.content}
            </ReactMarkdown>
          </div>

          {/* Vendor stats bubble (Phase-7 feature) */}
          {vendorStats && vendorStats.length > 0 && (
            <div className="border-t border-gray-100">
              <button
                onClick={() => setShowVendorStats(!showVendorStats)}
                className="w-full flex items-center justify-between px-4 py-2 text-xs text-gray-500 hover:bg-gray-50 transition-colors"
              >
                <span className="flex items-center space-x-1.5 font-medium text-gray-600">
                  <TrendingUp className="w-3.5 h-3.5" />
                  <span>Vendor Quick Stats</span>
                </span>
                {showVendorStats ? (
                  <ChevronDown className="w-3.5 h-3.5" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5" />
                )}
              </button>

              {showVendorStats && (
                <div className="px-4 pb-4 space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <div className="bg-blue-50 border border-blue-100 rounded-md p-3">
                      <div className="text-xs text-blue-500 font-medium mb-0.5">
                        Highest Parcel Volume
                      </div>
                      <div className="text-sm font-semibold text-blue-800">{maxVolume.vendor}</div>
                      <div className="text-xs text-blue-600">
                        {maxVolume.parcel_count} unique tracking #s
                      </div>
                    </div>
                    <div className="bg-emerald-50 border border-emerald-100 rounded-md p-3">
                      <div className="text-xs text-emerald-500 font-medium mb-0.5">
                        Highest Charge Amount
                      </div>
                      <div className="text-sm font-semibold text-emerald-800">
                        {maxAmount.vendor}
                      </div>
                      <div className="text-xs text-emerald-600">
                        ${Number(maxAmount.total_amount).toFixed(2)}
                      </div>
                    </div>
                  </div>
                  <table className="w-full text-xs border-collapse">
                    <thead>
                      <tr className="text-gray-500 border-b border-gray-100">
                        <th className="text-left py-1 font-medium">Vendor</th>
                        <th className="text-right py-1 font-medium">Parcels</th>
                        <th className="text-right py-1 font-medium">Amount</th>
                      </tr>
                    </thead>
                    <tbody>
                      {vendorStats.map((row, i) => (
                        <tr key={i} className="border-b border-gray-50 last:border-0">
                          <td className="py-1 text-gray-700">{row.vendor}</td>
                          <td className="py-1 text-right text-gray-600">{row.parcel_count}</td>
                          <td className="py-1 text-right text-gray-600">
                            ${Number(row.total_amount).toFixed(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    );
  }

  // Plain system message
  return (
    <div className="flex justify-center">
      <div
        className={`message-system flex items-center space-x-2 ${
          message.type === 'error'
            ? 'bg-error-50 text-error-700 border-error-200'
            : message.type === 'success'
              ? 'bg-success-50 text-success-700 border-success-200'
              : 'bg-gray-100 text-gray-600'
        }`}
      >
        {renderMessageIcon()}
        <span className="text-sm">{message.content}</span>
        <span className="text-xs opacity-60">{formatTimestamp(message.timestamp)}</span>
      </div>
    </div>
  );
};

export default MessageBubble;
