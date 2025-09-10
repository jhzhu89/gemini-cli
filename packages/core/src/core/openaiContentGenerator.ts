/**
 * OpenAI ContentGenerator Implementation
 * 
 * This implementation follows OpenAI's official Chat Completions API and agents SDK patterns.
 * Key architectural decisions based on SDK analysis:
 * 
 * 1. Content Type Handling:
 *    - OpenAI Chat Completions API only returns simple strings (ChatCompletionMessage.content: string | null)
 *    - Complex content arrays are NOT supported by the API
 *    - This is confirmed by official openai-agents-js SDK which uses: text: content || ''
 * 
 * 2. Streaming vs Non-streaming:
 *    - Both modes use identical simple string processing
 *    - Delta.content is also string | null, not complex arrays
 * 
 * 3. Reasoning Support:
 *    - Uses Gemini's native 'thought' field for better integration
 *    - Follows third-party provider pattern from official agents SDK
 * 
 * This implementation prioritizes compatibility with OpenAI's actual API behavior
 * rather than theoretical complex content types that are not supported.
 */

import type {
  CountTokensResponse,
  GenerateContentResponse,
  GenerateContentParameters,
  CountTokensParameters,
  EmbedContentResponse,
  EmbedContentParameters,
  Content,
  Part,
  ToolListUnion,
  FunctionCall,
} from '@google/genai';
import { FinishReason } from '@google/genai';
import OpenAI, { AzureOpenAI } from 'openai';
import type { Stream } from 'openai/streaming';
import type { ChatCompletionChunk, ChatCompletion } from 'openai/resources/chat';
import type { CompletionUsage } from 'openai/resources/completions';
import type { ContentGenerator } from './contentGenerator.js';
import { encoding_for_model } from 'tiktoken';

export interface OpenAIConfig {
  apiKey: string;
  azureEndpoint?: string;
  azureApiVersion?: string;
  azureDeployment?: string;
  model?: string;
}

const FAKE_ID = 'FAKE_ID';

interface OutputText {
  text: string;
  type: 'output_text';
  providerData: {
    annotations: any[];
  };
}

interface Refusal {
  refusal: string;
  type: 'refusal';
}

interface FunctionCallItem {
  id: string;
  type: 'function_call';
  callId: string;
  name: string;
  arguments: string;
}

interface StreamingState {
  started: boolean;
  text_content_index_and_output: [number, OutputText] | null;
  refusal_content_index_and_output: [number, Refusal] | null;
  function_calls: Record<number, FunctionCallItem>;
  reasoning: string;
}

export class OpenAIContentGenerator implements ContentGenerator {
  private openaiClient: OpenAI;
  private modelName: string;
  private tokenizer: any;

  constructor(config: OpenAIConfig) {
    const azureOptions: {
      endpoint: string;
      apiKey: string;
      deployment: string;
      apiVersion: string;
    } = {
      endpoint: config.azureEndpoint!,
      apiKey: config.apiKey,
      deployment: config.azureDeployment || config.model!,
      apiVersion: config.azureApiVersion || '2024-04-01-preview'
    };
    
    try {
      this.openaiClient = new AzureOpenAI(azureOptions);
    } catch (error) {
      console.error(`❌ [ERROR] Failed to create Azure OpenAI client:`, error);
      throw error;
    }
    
    this.modelName = config.azureDeployment || config.model || 'gpt-4.1';
    
    try {
      this.tokenizer = encoding_for_model(this.modelName as any);
    } catch {
      this.tokenizer = encoding_for_model('gpt-4o-mini');
    }
  }

  async generateContent(
    request: GenerateContentParameters,
    userPromptId: string,
  ): Promise<GenerateContentResponse> {
    const openaiRequest = this.convertGeminiToOpenAIRequest(request);
    const response = await this.openaiClient.chat.completions.create(openaiRequest) as ChatCompletion;
    return this.convertOpenAIToGeminiResponse(response);
  }

  async generateContentStream(
    request: GenerateContentParameters,
    userPromptId: string,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const openaiRequest = this.convertGeminiToOpenAIRequest(request);
    
    const stream = await this.openaiClient.chat.completions.create({
      ...openaiRequest,
      stream: true,
    });
    
    return this.convertOpenAIStreamToGeminiResponses(stream);
  }

  async countTokens(request: CountTokensParameters): Promise<CountTokensResponse> {
    try {
      const openaiRequest = this.convertGeminiToOpenAIRequest({
        contents: request.contents,
        model: request.model,
        config: {}
      });
      
      const tokenCount = this.countOpenAITokens(openaiRequest.messages);
      const adjustedCount = Math.ceil(tokenCount * 1.1);
      
      return { totalTokens: adjustedCount };
    } catch (error) {
      const textContent = this.extractTextFromContents(request.contents);
      const estimatedTokens = Math.ceil(textContent.length / 4);
      return { totalTokens: estimatedTokens };
    }
  }

  async embedContent(request: EmbedContentParameters): Promise<EmbedContentResponse> {
    throw new Error('Embedding not implemented for OpenAI');
  }

  private convertGeminiToOpenAIRequest(request: GenerateContentParameters): OpenAI.Chat.ChatCompletionCreateParams {
    const contents = this.toContents(request.contents);
    const messages = this.itemsToMessages(contents);
    
    const baseRequest: OpenAI.Chat.ChatCompletionCreateParams = {
      model: this.modelName,
      messages: messages,
      tools: this.convertToolsToOpenAIFormat(request.config?.tools),
      temperature: request.config?.temperature,
      max_tokens: request.config?.maxOutputTokens,
      top_p: request.config?.topP,
    };

    if (request.config?.responseJsonSchema && request.config?.responseMimeType === 'application/json') {
      baseRequest.response_format = {
        type: 'json_schema',
        json_schema: {
          name: 'response',
          strict: true,
          schema: this.ensureStrictJsonSchema(request.config.responseJsonSchema),
        },
      };
    }

    return baseRequest;
  }

  // Copy from official converter.ts
  private toContents(contents: any): Content[] {
    if (Array.isArray(contents)) {
      // it's a Content[] or a PartsUnion[]
      return contents.map((content) => this.toContent(content));
    }
    // it's a Content or a PartsUnion
    return [this.toContent(contents)];
  }

  private toContent(content: any): Content {
    if (Array.isArray(content)) {
      // it's a PartsUnion[]
      return {
        role: 'user',
        parts: this.toParts(content),
      };
    }
    if (typeof content === 'string') {
      // it's a string
      return {
        role: 'user',
        parts: [{ text: content }],
      };
    }
    if ('parts' in content) {
      // it's a Content - process parts to handle thought filtering
      return {
        ...content,
        parts: content.parts
          ? this.toParts(content.parts.filter((p: any) => p != null))
          : [],
      };
    }
    // it's a Part
    return {
      role: 'user',
      parts: [this.toPart(content)],
    };
  }

  private toParts(parts: any[]): Part[] {
    return parts.map((part) => this.toPart(part));
  }

  private toPart(part: any): Part {
    if (typeof part === 'string') {
      // it's a string
      return { text: part };
    }

    // Handle thought parts for CountToken API compatibility
    // The CountToken API expects parts to have certain required "oneof" fields initialized,
    // but thought parts don't conform to this schema and cause API failures
    if ('thought' in part && part.thought) {
      const thoughtText = `[Thought: ${part.thought}]`;

      const newPart = { ...part };
      delete (newPart as Record<string, unknown>)['thought'];

      const hasApiContent =
        'functionCall' in newPart ||
        'functionResponse' in newPart ||
        'inlineData' in newPart ||
        'fileData' in newPart;

      if (hasApiContent) {
        // It's a functionCall or other non-text part. Just strip the thought.
        return newPart;
      }

      // If no other valid API content, this must be a text part.
      // Combine existing text (if any) with the thought, preserving other properties.
      const text = (newPart as { text?: unknown }).text;
      const existingText = text ? String(text) : '';
      const combinedText = existingText
        ? `${existingText}\n${thoughtText}`
        : thoughtText;

      return {
        ...newPart,
        text: combinedText,
      };
    }

    return part;
  }

  private itemsToMessages(contents: Content[]): OpenAI.Chat.ChatCompletionMessageParam[] {
    const result: OpenAI.Chat.ChatCompletionMessageParam[] = [];
    
    for (let i = 0; i < contents.length; i++) {
      const content = contents[i];
      
      if (content.role === 'user') {
        const parts = content.parts || [];
        const hasFunctionResponse = parts.some(part => 
          typeof part === 'object' && part && 'functionResponse' in part
        );
        
        if (hasFunctionResponse) {
          for (const part of parts) {
            if ('functionResponse' in part && part.functionResponse) {
              const toolCallId = part.functionResponse.id || 'unknown';
              const toolContent = JSON.stringify(part.functionResponse.response);
              result.push({
                role: 'tool',
                content: toolContent,
                tool_call_id: toolCallId,
              });
            }
          }
        } else {
          const userContent = this.extractTextFromParts(parts);
          result.push({
            role: 'user',
            content: userContent,
          });
        }
      } else if (content.role === 'model') {
        const parts = content.parts || [];
        const textContent = this.extractTextFromParts(parts);
        const toolCalls = this.extractToolCallsFromParts(parts);
        
        if (textContent || toolCalls.length > 0) {
          const assistantMsg = {
            role: 'assistant' as const,
            content: textContent || null,
            tool_calls: toolCalls.length > 0 ? toolCalls : undefined,
          };
          result.push(assistantMsg);
        }
      }
    }
    
    return result;
  }

  private ensureStrictJsonSchema(schema: any): any {
    if (typeof schema !== 'object' || schema === null) {
      return schema;
    }
    
    const out = { ...schema };
    
    if (out.type === 'object' || (!out.type && out.properties)) {
      out.type = 'object';
      out.additionalProperties = false;
      
      if (out.properties && typeof out.properties === 'object') {
        const propertyKeys = Object.keys(out.properties);
        out.required = propertyKeys;
        
        const newProperties: any = {};
        for (const [key, value] of Object.entries(out.properties)) {
          newProperties[key] = this.ensureStrictJsonSchema(value);
        }
        out.properties = newProperties;
      } else {
        out.properties = {};
        out.required = [];
      }
    }
    
    if (out.items) {
      out.items = this.ensureStrictJsonSchema(out.items);
    }
    
    return out;
  }

  private hasIncompatibleConstructs(schema: any): boolean {
    if (typeof schema !== 'object' || schema === null) return false;
    
    const incompatibleKeys = ['oneOf', 'anyOf', 'allOf', '$ref'];
    for (const key of incompatibleKeys) {
      if (key in schema) return true;
    }
    
    if (schema.properties) {
      for (const prop of Object.values(schema.properties)) {
        if (this.hasIncompatibleConstructs(prop)) return true;
      }
    }
    
    if (schema.items) {
      if (this.hasIncompatibleConstructs(schema.items)) return true;
    }
    
    return false;
  }

  private convertToolsToOpenAIFormat(tools?: ToolListUnion): OpenAI.Chat.ChatCompletionTool[] {
    if (!tools) return [];
    
    const result: OpenAI.Chat.ChatCompletionTool[] = [];
    
    for (const tool of tools) {
      if ('functionDeclarations' in tool && tool.functionDeclarations) {
        for (const funcDecl of tool.functionDeclarations) {
          const rawSchema = funcDecl.parametersJsonSchema as any || {};
          
          const baseSchema = {
            type: 'object',
            properties: rawSchema.properties || {},
            required: rawSchema.required || [],
            additionalProperties: rawSchema.additionalProperties ?? false,
          };
          
          let finalSchema;
          let strict = true;
          
          if (this.hasIncompatibleConstructs(rawSchema)) {
            finalSchema = {
              ...baseSchema,
              additionalProperties: true,
            };
            strict = false;
          } else {
            finalSchema = this.ensureStrictJsonSchema({
              ...rawSchema,
              ...baseSchema,
            });
          }
          
          result.push({
            type: 'function',
            function: {
              name: funcDecl.name || '',
              description: funcDecl.description || '',
              parameters: finalSchema,
              strict,
            },
          });
        }
      }
      else if ('tool' in tool) {
        console.warn('CallableTool is not supported in OpenAI conversion');
      }
    }
    
    return result;
  }

  private extractTextFromParts(parts: Part[]): string {
    return parts
      .filter((part): part is { text: string } => 'text' in part)
      .map(part => part.text)
      .join('');
  }

  private extractToolCallsFromParts(parts: Part[]): OpenAI.Chat.ChatCompletionMessageToolCall[] {
    const toolCalls: OpenAI.Chat.ChatCompletionMessageToolCall[] = [];
    
    for (const part of parts) {
      if ('functionCall' in part && part.functionCall) {
        // Use existing ID if it's already in OpenAI format, otherwise generate one
        let toolCallId = part.functionCall.id;
        
        if (!toolCallId || !toolCallId.startsWith('call_')) {
          // Generate OpenAI-style ID if not present or not in correct format
          toolCallId = `call_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
        }
        
        toolCalls.push({
          id: toolCallId,
          type: 'function',
          function: {
            name: part.functionCall.name || '',
            arguments: JSON.stringify(part.functionCall.args || {}),
          },
        });
      }
    }
    
    return toolCalls;
  }

  private convertOpenAIToGeminiResponse(response: ChatCompletion): GenerateContentResponse {
    const choice = response.choices[0];
    const parts: Part[] = [];
    
    // Handle content and reasoning together for better integration
    const hasContent = choice.message.content;
    const hasReasoning = 'reasoning' in choice.message && (choice.message as any).reasoning;
    
    if (hasContent || hasReasoning) {
      const part: any = {};
      
      if (hasContent) {
        // OpenAI Chat Completions API only returns simple strings for content
        // Complex content arrays are not supported by the API (confirmed by SDK analysis)
        // See: ChatCompletionMessage.content: string | null in OpenAI SDK types
        part.text = choice.message.content || '';
      }
      
      if (hasReasoning) {
        part.thought = (choice.message as any).reasoning;
      }
      
      if (part.text || part.thought) {
        parts.push(part);
      }
    }
    
    const functionCalls: FunctionCall[] = [];
    
    if (choice.message.tool_calls) {
      for (const toolCall of choice.message.tool_calls) {
        if (toolCall.type === 'function') {
          let args: any;
          try {
            args = JSON.parse(toolCall.function.arguments);
          } catch {
            args = {};
          }
          
          parts.push({
            functionCall: {
              id: toolCall.id,
              name: toolCall.function.name,
              args,
            },
          });
          
          functionCalls.push({
            id: toolCall.id,
            name: toolCall.function.name,
            args,
          });
        }
      }
    }

    return {
      candidates: [{
        content: { role: 'model', parts },
        finishReason: this.mapFinishReason(choice.finish_reason),
        safetyRatings: [],
        index: 0,
      }],
      usageMetadata: {
        promptTokenCount: response.usage?.prompt_tokens || 0,
        candidatesTokenCount: response.usage?.completion_tokens || 0,
        totalTokenCount: response.usage?.total_tokens || 0,
        cachedContentTokenCount: (response.usage as any)?.prompt_tokens_details?.cached_tokens ?? 0,
      },
      promptFeedback: { safetyRatings: [] },
      text: undefined,
      data: undefined,
      functionCalls: functionCalls.length > 0 ? functionCalls : undefined,
      executableCode: undefined,
      codeExecutionResult: undefined,
    };
  }

  private async* convertOpenAIStreamToGeminiResponses(
    stream: Stream<ChatCompletionChunk>
  ): AsyncGenerator<GenerateContentResponse> {
    let usage: CompletionUsage | undefined = undefined;
    const state: StreamingState = {
      started: false,
      text_content_index_and_output: null,
      refusal_content_index_and_output: null,
      function_calls: {},
      reasoning: '',
    };

    for await (const chunk of stream) {
      if (!state.started) {
        state.started = true;
      }

      usage = (chunk as any).usage || undefined;

      if (!chunk.choices?.[0]?.delta) continue;
      const delta = chunk.choices[0].delta;

      if (delta.content) {
        if (!state.text_content_index_and_output) {
          state.text_content_index_and_output = [
            !state.refusal_content_index_and_output ? 0 : 1,
            { text: '', type: 'output_text', providerData: { annotations: [] } },
          ];
        }
        state.text_content_index_and_output[1].text += delta.content;
        
        yield this.createTextDeltaResponse(delta.content);
      }

      if (
        'reasoning' in delta &&
        delta.reasoning &&
        typeof delta.reasoning === 'string'
      ) {
        state.reasoning += delta.reasoning;
      }

      if ('refusal' in delta && delta.refusal) {
        if (!state.refusal_content_index_and_output) {
          state.refusal_content_index_and_output = [
            !state.text_content_index_and_output ? 0 : 1,
            { refusal: '', type: 'refusal' },
          ];
        }
        state.refusal_content_index_and_output[1].refusal += delta.refusal;
      }

      if (delta.tool_calls) {
        for (const tc_delta of delta.tool_calls) {
          if (!(tc_delta.index in state.function_calls)) {
            state.function_calls[tc_delta.index] = {
              id: FAKE_ID,
              arguments: '',
              name: '',
              type: 'function_call',
              callId: tc_delta.id || '',
            };
          }
          const tc_function = tc_delta.function;
          state.function_calls[tc_delta.index].arguments += tc_function?.arguments || '';
          state.function_calls[tc_delta.index].name += tc_function?.name || '';
          if (tc_delta.id) {
            state.function_calls[tc_delta.index].callId = tc_delta.id;
          }
        }
      }
    }

    yield this.createFinalResponse(state, usage);
  }

  private createTextDeltaResponse(text: string): GenerateContentResponse {
    return {
      candidates: [{
        content: { 
          role: 'model', 
          parts: [{ text }] 
        },
        finishReason: undefined,
        safetyRatings: [],
        index: 0,
      }],
      usageMetadata: {
        promptTokenCount: 0,
        candidatesTokenCount: 0,
        totalTokenCount: 0,
      },
      promptFeedback: { safetyRatings: [] },
      text: undefined,
      data: undefined,
      functionCalls: undefined,
      executableCode: undefined,
      codeExecutionResult: undefined,
    };
  }

  private createFinalResponse(state: StreamingState, usage?: CompletionUsage): GenerateContentResponse {
    const parts: Part[] = [];
    
    // Handle text content and reasoning together using Gemini's native thought mechanism
    const hasTextContent = state.text_content_index_and_output && state.text_content_index_and_output[1].text;
    const hasReasoning = state.reasoning;
    
    if (hasTextContent || hasReasoning) {
      const part: any = {}; // Use any to allow thought property
      
      if (hasTextContent) {
        part.text = state.text_content_index_and_output![1].text;
      }
      
      if (hasReasoning) {
        // Use Gemini's native thought field
        part.thought = state.reasoning;
      }
      
      parts.push(part);
    }
    
    if (state.refusal_content_index_and_output) {
      const refusalContent = state.refusal_content_index_and_output[1].refusal;
      if (refusalContent) {
        parts.push({ text: `[REFUSAL: ${refusalContent}]` });
      }
    }

    const functionCalls: FunctionCall[] = [];

    for (const function_call of Object.values(state.function_calls)) {
      let args: any;
      try {
        args = JSON.parse(function_call.arguments);
      } catch {
        args = {};
      }
      
      parts.push({
        functionCall: {
          id: function_call.callId,
          name: function_call.name,
          args,
        },
      });
      
      functionCalls.push({
        id: function_call.callId,
        name: function_call.name,
        args,
      });
    }

    return {
      candidates: [{
        content: { role: 'model', parts },
        finishReason: FinishReason.STOP,
        safetyRatings: [],
        index: 0,
      }],
      usageMetadata: {
        promptTokenCount: usage?.prompt_tokens ?? 0,
        candidatesTokenCount: usage?.completion_tokens ?? 0,
        totalTokenCount: usage?.total_tokens ?? 0,
        cachedContentTokenCount: (usage as any)?.prompt_tokens_details?.cached_tokens ?? 0,
      },
      promptFeedback: { safetyRatings: [] },
      text: undefined,
      data: undefined,
      functionCalls: functionCalls.length > 0 ? functionCalls : undefined,
      executableCode: undefined,
      codeExecutionResult: undefined,
    };
  }

  private countOpenAITokens(messages: OpenAI.Chat.ChatCompletionMessageParam[]): number {
    let totalTokens = 0;
    
    for (const message of messages) {
      totalTokens += 3;
      
      if (typeof message.content === 'string') {
        totalTokens += this.tokenizer.encode(message.content).length;
      } else if (Array.isArray(message.content)) {
        for (const part of message.content) {
          if (part.type === 'text') {
            totalTokens += this.tokenizer.encode(part.text).length;
          }
        }
      }
      
      if ('tool_calls' in message && message.tool_calls) {
        for (const toolCall of message.tool_calls) {
          if (toolCall.type === 'function') {
            totalTokens += this.tokenizer.encode(toolCall.function.name).length;
            totalTokens += this.tokenizer.encode(toolCall.function.arguments).length;
            totalTokens += 3;
          }
        }
      }
    }
    
    totalTokens += 3;
    return totalTokens;
  }

  private extractTextFromContents(contents: any): string {
    // Handle ContentListUnion properly using official converter
    const normalizedContents = this.toContents(contents);
    
    return normalizedContents
      .map((content: Content) => 
        content.parts
          ?.map((part: any) => part.text || '')
          ?.join(' ') || ''
      )
      .join(' ');
  }

  private mapFinishReason(reason: string | null): FinishReason {
    switch (reason) {
      case 'stop':
        return FinishReason.STOP;
      case 'length':
        return FinishReason.MAX_TOKENS;
      case 'content_filter':
        return FinishReason.SAFETY;
      case 'tool_calls':
        return FinishReason.STOP;
      default:
        return FinishReason.OTHER;
    }
  }
}
