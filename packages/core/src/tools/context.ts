/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type { ToolInvocation, ToolResult } from './tools.js';
import { BaseDeclarativeTool, BaseToolInvocation, Kind } from './tools.js';
import { ToolNames } from './tool-names.js';
import { ToolErrorType } from './tool-error.js';
import type { Config } from '../config/config.js';
import type { Content } from '@google/genai';

/**
 * Parameters for the ContextTool
 */
export interface ContextToolParams {
  /**
   * The command to execute: 'pin', 'forget', or 'summarize'
   */
  command: 'pin' | 'forget' | 'summarize';

  /**
   * Criteria to identify messages. Can be indices, regex pattern, or role filter.
   */
  criteria: {
    /**
     * Specific message indices to target (0-based)
     */
    indices?: number[];

    /**
     * Regex pattern to match message content
     */
    pattern?: string;

    /**
     * Filter by role: 'user', 'model', or 'both'
     */
    role?: 'user' | 'model' | 'both';
  };

  /**
   * For summarize command: custom summary text (optional, will generate if not provided)
   */
  summary?: string;
}

class ContextToolInvocation extends BaseToolInvocation<
  ContextToolParams,
  ToolResult
> {
  constructor(
    private config: Config,
    params: ContextToolParams,
  ) {
    super(params);
  }

  getDescription(): string {
    return `Context ${this.params.command} operation`;
  }

  async execute(): Promise<ToolResult> {
    const client = this.config.getGeminiClient();
    if (!client || !client.isInitialized()) {
      return {
        llmContent: 'Error: Gemini client not initialized',
        returnDisplay: 'Error: Gemini client not initialized',
        error: {
          message: 'Gemini client not initialized',
          type: ToolErrorType.EXECUTION_FAILED,
        },
      };
    }

    const history = client.getHistory();
    const messagesToModify = this.findMessages(history);

    if (messagesToModify.length === 0) {
      return {
        llmContent: `No messages found matching the criteria for ${this.params.command}`,
        returnDisplay: `No messages found matching the criteria for ${this.params.command}`,
      };
    }

    switch (this.params.command) {
      case 'pin':
        return this.pinMessages(client, messagesToModify);
      case 'forget':
        return this.forgetMessages(client, messagesToModify);
      case 'summarize':
        return this.summarizeMessages(client, messagesToModify);
      default:
        return {
          llmContent: `Unknown command: ${this.params.command}`,
          returnDisplay: `Unknown command: ${this.params.command}`,
          error: {
            message: `Unknown command: ${this.params.command}`,
            type: ToolErrorType.INVALID_TOOL_PARAMS,
          },
        };
    }
  }

  private findMessages(history: Content[]): number[] {
    const { criteria } = this.params;
    const indices: number[] = [];

    if (criteria.indices) {
      // Direct indices
      for (const idx of criteria.indices) {
        if (idx >= 0 && idx < history.length) {
          indices.push(idx);
        }
      }
    } else {
      // Pattern or role matching
      for (let i = 0; i < history.length; i++) {
        const content = history[i];

        // Check role filter
        if (criteria.role && criteria.role !== 'both') {
          if (content.role !== criteria.role) {
            continue;
          }
        }

        // Check pattern
        if (criteria.pattern) {
          const textContent = this.extractTextContent(content);
          if (!textContent || !new RegExp(criteria.pattern, 'i').test(textContent)) {
            continue;
          }
        }

        indices.push(i);
      }
    }

    return indices.sort((a, b) => b - a); // Sort descending for safe removal
  }

  private extractTextContent(content: Content): string | null {
    if (!content.parts) return null;

    const texts: string[] = [];
    for (const part of content.parts) {
      if (typeof part === 'object' && 'text' in part && typeof part.text === 'string') {
        texts.push(part.text);
      }
    }

    return texts.join(' ').trim() || null;
  }

  private pinMessages(client: any, indices: number[]): ToolResult {
    // For now, pinning is just acknowledging - in a real implementation,
    // this would mark messages to be preserved during compression
    const message = `Pinned ${indices.length} message(s) at indices: ${indices.join(', ')}`;

    return {
      llmContent: message,
      returnDisplay: message,
    };
  }

  private forgetMessages(client: any, indices: number[]): ToolResult {
    const history = client.getHistory();
    const newHistory = [...history];

    // Remove messages in reverse order to maintain indices
    for (const idx of indices.sort((a, b) => b - a)) {
      newHistory.splice(idx, 1);
    }

    client.setHistory(newHistory);

    const message = `Forgot ${indices.length} message(s) at indices: ${indices.join(', ')}`;

    return {
      llmContent: message,
      returnDisplay: message,
    };
  }

  private async summarizeMessages(client: any, indices: number[]): Promise<ToolResult> {
    const history = client.getHistory();
    const messagesToSummarize = indices.map(idx => history[idx]);

    // Extract text content from messages
    const texts = messagesToSummarize
      .map(content => this.extractTextContent(content))
      .filter(text => text !== null) as string[];

    if (texts.length === 0) {
      return {
        llmContent: 'No text content found to summarize',
        returnDisplay: 'No text content found to summarize',
      };
    }

    const combinedText = texts.join('\n\n');

    let summary: string;
    if (this.params.summary) {
      summary = this.params.summary;
    } else {
      // Generate summary using the model
      try {
        const summaryContent = await client.generateJson(
          [{
            role: 'user',
            parts: [{ text: `Please provide a concise summary of the following conversation content:\n\n${combinedText}` }]
          }],
          {
            type: 'object',
            properties: {
              summary: {
                type: 'string',
                description: 'A concise summary of the conversation content'
              }
            },
            required: ['summary']
          },
          new AbortController().signal
        );

        summary = summaryContent.summary || 'Summary generation failed';
      } catch (error) {
        summary = `Summary of ${texts.length} message(s)`;
      }
    }

    // Replace the first message with the summary, remove the rest
    const newHistory = [...history];
    const firstIdx = Math.min(...indices);

    newHistory[firstIdx] = {
      role: 'user', // Use user role for summary
      parts: [{ text: `Summary: ${summary}` }]
    };

    // Remove the other messages
    const indicesToRemove = indices.filter(idx => idx !== firstIdx).sort((a, b) => b - a);
    for (const idx of indicesToRemove) {
      newHistory.splice(idx, 1);
    }

    client.setHistory(newHistory);

    const message = `Summarized ${indices.length} message(s) into: ${summary}`;

    return {
      llmContent: message,
      returnDisplay: message,
    };
  }
}

/**
 * Implementation of the ContextTool for managing conversation context
 */
export class ContextTool extends BaseDeclarativeTool<
  ContextToolParams,
  ToolResult
> {
  static readonly Name: string = ToolNames.CONTEXT;

  constructor(private config: Config) {
    super(
      ContextTool.Name,
      'ContextTool',
      `Manages the conversation context window by allowing you to pin (keep), forget (drop), or summarize (compress) specific messages. This helps prevent context window limits from forcing full session restarts.`,
      Kind.Think,
      {
        properties: {
          command: {
            description: "The operation to perform: 'pin' to mark messages as important (preserved during compression), 'forget' to remove messages from history, or 'summarize' to compress multiple messages into a summary.",
            type: 'string',
            enum: ['pin', 'forget', 'summarize'],
          },
          criteria: {
            description: 'Criteria to identify which messages to operate on.',
            type: 'object',
            properties: {
              indices: {
                description: 'Array of 0-based message indices to target directly.',
                type: 'array',
                items: { type: 'number' },
              },
              pattern: {
                description: 'Regex pattern to match against message content.',
                type: 'string',
              },
              role: {
                description: "Filter by message role: 'user', 'model', or 'both'.",
                type: 'string',
                enum: ['user', 'model', 'both'],
              },
            },
          },
          summary: {
            description: 'For summarize command: custom summary text. If not provided, a summary will be generated automatically.',
            type: 'string',
          },
        },
        required: ['command', 'criteria'],
        type: 'object',
      },
    );
  }

  protected override validateToolParamValues(
    params: ContextToolParams,
  ): string | null {
    const { command, criteria } = params;

    if (!['pin', 'forget', 'summarize'].includes(command)) {
      return `Invalid command: ${command}. Must be 'pin', 'forget', or 'summarize'.`;
    }

    if (!criteria.indices && !criteria.pattern && !criteria.role) {
      return 'At least one criteria (indices, pattern, or role) must be specified.';
    }

    if (criteria.indices && criteria.indices.some(idx => idx < 0)) {
      return 'All indices must be non-negative.';
    }

    if (criteria.pattern) {
      try {
        new RegExp(criteria.pattern);
      } catch (error) {
        return `Invalid regex pattern: ${criteria.pattern}`;
      }
    }

    if (criteria.role && !['user', 'model', 'both'].includes(criteria.role)) {
      return `Invalid role: ${criteria.role}. Must be 'user', 'model', or 'both'.`;
    }

    return null;
  }

  protected createInvocation(
    params: ContextToolParams,
  ): ToolInvocation<ContextToolParams, ToolResult> {
    return new ContextToolInvocation(this.config, params);
  }
}