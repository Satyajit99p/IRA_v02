import { useCallback, useState } from 'react';
import { sessionAPI, messageAPI, handleAPIError } from '../services/api';

/**
 * Plain HTTP chat hook — replaces v01's useWebSocket.
 *
 * v01 nominally used a WebSocket for process-step streaming, but the backend
 * returned all steps inline in the HTTP response anyway (the socket was dead
 * infrastructure). This hook implements what actually happens: one POST per
 * turn; process steps, tool calls, citations, and timing arrive with the
 * response.
 */
export const useChat = () => {
  const [sessionId, setSessionId] = useState(null);
  const [currentModel, setCurrentModel] = useState('llama3.2');
  const [connectionStatus, setConnectionStatus] = useState('connecting');

  const createSession = useCallback(async (options = {}) => {
    setConnectionStatus('connecting');
    try {
      const response = await sessionAPI.create({
        model_preference: options.modelPreference || 'llama3.2',
        expires_hours: options.expiresHours || 24,
        metadata: {
          created_from: 'web_interface',
          user_agent: navigator.userAgent,
          ...options.metadata,
        },
      });
      setSessionId(response.data.id);
      setCurrentModel(response.data.model_preference);
      setConnectionStatus('connected');
      return response.data;
    } catch (error) {
      setConnectionStatus('disconnected');
      throw error;
    }
  }, []);

  const sendMessage = useCallback(
    async (content, { metadata = null, useHybridSearch = false } = {}) => {
      if (!sessionId) throw new Error('No active session');
      const response = await messageAPI.send(sessionId, content, metadata, useHybridSearch);
      return response.data; // typed ChatResponse
    },
    [sessionId],
  );

  return {
    sessionId,
    currentModel,
    setCurrentModel,
    connectionStatus,
    createSession,
    sendMessage,
    handleAPIError,
  };
};

export default useChat;
