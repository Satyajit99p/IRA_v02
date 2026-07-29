import React from 'react';
import { Loader2, CheckCircle, XCircle, Clock, PlayCircle } from 'lucide-react';

const STEP_NAMES = {
  file_processing: 'Processing Files',
  query_analysis: 'Analyzing Query',
  tool_selection: 'Selecting Tools',
  tool_execution: 'Executing Operations',
  retrieval: 'Retrieving Business Rules',
  response_generation: 'Generating Response',
};

const ProcessIndicator = ({ steps }) => {
  const getStepIcon = (status) => {
    const iconClass = 'w-4 h-4';
    switch (status) {
      case 'starting':
        return <PlayCircle className={`${iconClass} text-warning-600`} />;
      case 'in_progress':
        return <Loader2 className={`${iconClass} text-primary-600 animate-spin`} />;
      case 'completed':
        return <CheckCircle className={`${iconClass} text-success-600`} />;
      case 'failed':
        return <XCircle className={`${iconClass} text-error-600`} />;
      default:
        return <Clock className={`${iconClass} text-gray-400`} />;
    }
  };

  const getStepName = (step) =>
    STEP_NAMES[step] || step.replace(/_/g, ' ').replace(/\b\w/g, (l) => l.toUpperCase());

  const getStepDetails = (step) => {
    const details = step.details;
    if (!details) return null;

    const detailTexts = [];
    if (details.tool_prediction) detailTexts.push(`Tool: ${details.tool_prediction}`);
    if (details.confidence != null) {
      detailTexts.push(`Confidence: ${Math.round(details.confidence * 100)}%`);
    }
    if (details.tools_executed != null) {
      detailTexts.push(`${details.tools_executed} tool(s) executed`);
    }
    if (details.filename) detailTexts.push(`File: ${details.filename}`);
    return detailTexts.length > 0 ? detailTexts.join(' • ') : null;
  };

  if (!steps || steps.length === 0) return null;

  const completed = steps.filter((s) => s.status === 'completed').length;
  const failed = steps.some((s) => s.status === 'failed');
  const percentage = steps.length > 0 ? (completed / steps.length) * 100 : 0;

  return (
    <div className="border-b border-gray-200 bg-gray-50 p-4">
      <div className="flex items-center justify-between mb-3">
        <h4 className="text-sm font-medium text-gray-900">Processing Status</h4>
        <div className="flex items-center space-x-2">
          <div className="text-xs text-gray-500">
            {completed}/{steps.length} steps
          </div>
          <div className="w-24 bg-gray-200 rounded-full h-1.5">
            <div
              className={`h-1.5 rounded-full transition-all duration-300 ${
                failed ? 'bg-error-500' : 'bg-primary-600'
              }`}
              style={{ width: `${percentage}%` }}
            />
          </div>
        </div>
      </div>

      <div className="space-y-1">
        {steps.map((step, index) => (
          <div
            key={`${step.step}-${index}`}
            className="flex items-center justify-between py-1.5 px-3 rounded-lg text-sm bg-white border border-gray-100"
          >
            <div className="flex items-center space-x-3">
              {getStepIcon(step.status)}
              <span className="text-gray-800">{step.name || getStepName(step.step)}</span>
              {getStepDetails(step) && (
                <span className="text-xs text-gray-500">{getStepDetails(step)}</span>
              )}
            </div>
            {step.duration_ms != null && (
              <span className="text-xs font-mono text-gray-400">
                {Math.round(step.duration_ms)}ms
              </span>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};

export default ProcessIndicator;
