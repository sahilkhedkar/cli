/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, vi, beforeEach, type Mock } from 'vitest';
import type { ContextToolParams } from './context.js';
import { ContextTool } from './context.js';
import type { Config } from '../config/config.js';
import type { GeminiClient } from '../core/client.js';
import type { Content } from '@google/genai';

describe('ContextTool', () => {
  let mockConfig: Config;
  let mockGeminiClient: GeminiClient;
  let tool: ContextTool;

  beforeEach(() => {
    mockGeminiClient = {
      isInitialized: vi.fn(),
      getHistory: vi.fn(),
      setHistory: vi.fn(),
      generateJson: vi.fn(),
    } as unknown as GeminiClient;

    (mockGeminiClient.isInitialized as Mock).mockReturnValue(true);

    mockConfig = {
      getGeminiClient: vi.fn(),
    } as unknown as Config;

    (mockConfig.getGeminiClient as Mock).mockReturnValue(mockGeminiClient);

    tool = new ContextTool(mockConfig);
  });

  describe('build', () => {
    it('should create invocation for valid forget command', () => {
      const params: ContextToolParams = {
        command: 'forget',
        criteria: {
          indices: [0, 1],
        },
      };
      const result = tool.build(params);
      expect(result).toBeDefined();
    });

    it('should create invocation for valid summarize command', () => {
      const params: ContextToolParams = {
        command: 'summarize',
        criteria: {
          pattern: 'test',
        },
      };
      const result = tool.build(params);
      expect(result).toBeDefined();
    });

    it('should throw error for invalid command', () => {
      const params = {
        command: 'invalid' as any,
        criteria: { indices: [0] },
      };
      expect(() => tool.build(params)).toThrow('must be equal to one of the allowed values');
    });

    it('should throw error for missing criteria', () => {
      const params = {
        command: 'forget' as const,
        criteria: {},
      };
      expect(() => tool.build(params)).toThrow('At least one criteria');
    });
  });

  describe('execute', () => {
    it('should return error if client not initialized', async () => {
      (mockGeminiClient.isInitialized as Mock).mockReturnValue(false);

      const params: ContextToolParams = {
        command: 'forget',
        criteria: { indices: [0] },
      };
      const invocation = tool.build(params);
      const result = await invocation.execute(new AbortController().signal);

      expect(result.error?.message).toBe('Gemini client not initialized');
    });

    it('should forget messages by indices', async () => {
      const history: Content[] = [
        { role: 'user', parts: [{ text: 'Hello' }] },
        { role: 'model', parts: [{ text: 'Hi there' }] },
        { role: 'user', parts: [{ text: 'How are you?' }] },
      ];

      (mockGeminiClient.getHistory as Mock).mockReturnValue(history);

      const params: ContextToolParams = {
        command: 'forget',
        criteria: { indices: [1] },
      };
      const invocation = tool.build(params);
      const result = await invocation.execute(new AbortController().signal);

      expect(result.llmContent).toContain('Forgot 1 message');
      expect(mockGeminiClient.setHistory).toHaveBeenCalledWith([
        { role: 'user', parts: [{ text: 'Hello' }] },
        { role: 'user', parts: [{ text: 'How are you?' }] },
      ]);
    });

    it('should summarize messages', async () => {
      const history: Content[] = [
        { role: 'user', parts: [{ text: 'First message' }] },
        { role: 'model', parts: [{ text: 'Response' }] },
      ];

      (mockGeminiClient.getHistory as Mock).mockReturnValue(history);
      (mockGeminiClient.generateJson as Mock).mockResolvedValue({ summary: 'Test summary' });

      const params: ContextToolParams = {
        command: 'summarize',
        criteria: { indices: [0, 1] },
      };
      const invocation = tool.build(params);
      const result = await invocation.execute(new AbortController().signal);

      expect(result.llmContent).toContain('Summarized 2 message');
      expect(mockGeminiClient.setHistory).toHaveBeenCalledWith([
        { role: 'user', parts: [{ text: 'Summary: Test summary' }] },
      ]);
    });

    it('should pin messages (acknowledgment only)', async () => {
      const history: Content[] = [
        { role: 'user', parts: [{ text: 'Important message' }] },
      ];

      (mockGeminiClient.getHistory as Mock).mockReturnValue(history);

      const params: ContextToolParams = {
        command: 'pin',
        criteria: { indices: [0] },
      };
      const invocation = tool.build(params);
      const result = await invocation.execute(new AbortController().signal);

      expect(result.llmContent).toContain('Pinned 1 message');
      expect(mockGeminiClient.setHistory).not.toHaveBeenCalled();
    });
  });
});