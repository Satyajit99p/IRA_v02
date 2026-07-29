import React, { Fragment, useEffect, useState } from 'react';
import { Listbox, Transition } from '@headlessui/react';
import { ChevronDown, Check, Wifi, WifiOff } from 'lucide-react';
import toast from 'react-hot-toast';
import clsx from 'clsx';

import { modelAPI, handleAPIError } from '../services/api';

const ModelSelector = ({ sessionId, currentModel, onModelChange }) => {
  const [availableModels, setAvailableModels] = useState({});
  const [selectedModel, setSelectedModel] = useState({ name: currentModel, provider: 'ollama' });
  const [isLoading, setIsLoading] = useState(true);
  const [isChanging, setIsChanging] = useState(false);
  const [modelHealth, setModelHealth] = useState({});

  useEffect(() => {
    loadAvailableModels();
    checkModelHealth();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (currentModel !== selectedModel.name) {
      setSelectedModel((prev) => ({ ...prev, name: currentModel }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentModel]);

  const loadAvailableModels = async () => {
    try {
      setIsLoading(true);
      // v02 GET /models: { models: { ollama: [names], openai: [names] }, default_model }
      const response = await modelAPI.list();
      setAvailableModels(response.data.models || {});
    } catch (error) {
      console.error('Failed to load models:', error);
      toast.error('Failed to load available models');
    } finally {
      setIsLoading(false);
    }
  };

  const checkModelHealth = async () => {
    try {
      const response = await modelAPI.checkHealth();
      setModelHealth(response.data.providers || {});
    } catch (error) {
      console.error('Failed to check model health:', error);
    }
  };

  const flattenModels = (models) => {
    const flattened = [];
    Object.entries(models).forEach(([provider, modelList]) => {
      (modelList || []).forEach((name) => {
        flattened.push({
          name,
          provider,
          available: modelHealth[provider] !== false,
          id: `${provider}:${name}`,
        });
      });
    });
    return flattened;
  };

  const handleModelChange = async (newModel) => {
    if (newModel.name === selectedModel.name && newModel.provider === selectedModel.provider) {
      return;
    }

    setIsChanging(true);
    try {
      await modelAPI.select(sessionId, newModel.name, newModel.provider);
      setSelectedModel(newModel);
      onModelChange?.(newModel.name);
      toast.success(`Switched to ${newModel.name}`);
    } catch (error) {
      toast.error(`Failed to switch model: ${handleAPIError(error)}`);
    } finally {
      setIsChanging(false);
    }
  };

  const getModelIcon = (provider, available) => {
    if (!available) return <WifiOff className="w-4 h-4 text-gray-400" />;
    switch (provider) {
      case 'ollama':
        return <div className="w-4 h-4 rounded bg-blue-500" />;
      case 'openai':
        return <div className="w-4 h-4 rounded bg-green-500" />;
      default:
        return <Wifi className="w-4 h-4 text-gray-500" />;
    }
  };

  const allModels = flattenModels(availableModels);
  const currentSelectedModel =
    allModels.find(
      (m) => m.name === selectedModel.name && m.provider === selectedModel.provider,
    ) ||
    allModels.find((m) => m.name === selectedModel.name) ||
    allModels[0];

  if (isLoading) {
    return (
      <div className="flex items-center space-x-2">
        <div className="w-4 h-4 bg-gray-300 rounded animate-pulse" />
        <span className="text-sm text-gray-500">Loading models...</span>
      </div>
    );
  }

  if (allModels.length === 0) {
    return (
      <div className="flex items-center space-x-2 text-sm text-gray-500">
        <WifiOff className="w-4 h-4" />
        <span>No models available</span>
      </div>
    );
  }

  return (
    <div className="flex items-center space-x-3">
      <span className="text-sm font-medium text-gray-700">Model:</span>

      <Listbox value={currentSelectedModel} onChange={handleModelChange} disabled={isChanging}>
        <div className="relative">
          <Listbox.Button className="relative w-48 cursor-pointer rounded-lg bg-white py-2 pl-3 pr-10 text-left border border-gray-300 focus:outline-none sm:text-sm">
            <span className="flex items-center space-x-2 truncate">
              {currentSelectedModel && (
                <>
                  {getModelIcon(currentSelectedModel.provider, currentSelectedModel.available)}
                  <span className="text-sm">{currentSelectedModel.name}</span>
                  <span className="text-xs text-gray-500">({currentSelectedModel.provider})</span>
                </>
              )}
            </span>
            <span className="pointer-events-none absolute inset-y-0 right-0 flex items-center pr-2">
              {isChanging ? (
                <div className="w-4 h-4 border-2 border-gray-300 border-t-primary-600 rounded-full animate-spin" />
              ) : (
                <ChevronDown className="h-5 w-5 text-gray-400" aria-hidden="true" />
              )}
            </span>
          </Listbox.Button>

          <Transition
            as={Fragment}
            leave="transition ease-in duration-100"
            leaveFrom="opacity-100"
            leaveTo="opacity-0"
          >
            <Listbox.Options className="absolute z-10 mt-1 max-h-60 w-64 overflow-auto rounded-md bg-white py-1 text-base shadow-lg ring-1 ring-black ring-opacity-5 focus:outline-none sm:text-sm">
              {allModels.map((model) => (
                <Listbox.Option
                  key={model.id}
                  value={model}
                  className={({ active }) =>
                    clsx(
                      'relative cursor-pointer select-none py-2 pl-10 pr-4',
                      active ? 'bg-primary-50 text-primary-900' : 'text-gray-900',
                    )
                  }
                >
                  {({ selected }) => (
                    <>
                      <span className="flex items-center space-x-2">
                        {getModelIcon(model.provider, model.available)}
                        <span
                          className={clsx('truncate text-sm', selected && 'font-medium')}
                        >
                          {model.name}
                        </span>
                        <span className="text-xs text-gray-500">({model.provider})</span>
                      </span>
                      {selected && (
                        <span className="absolute inset-y-0 left-0 flex items-center pl-3 text-primary-600">
                          <Check className="h-4 w-4" aria-hidden="true" />
                        </span>
                      )}
                    </>
                  )}
                </Listbox.Option>
              ))}
            </Listbox.Options>
          </Transition>
        </div>
      </Listbox>
    </div>
  );
};

export default ModelSelector;
