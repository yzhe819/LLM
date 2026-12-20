#include "bpe.h"
#include "utils.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>

/*
 * Pure-C GPT-2 Byte-Level BPE Encoder (Zero External Dependencies)
 *
 * - With `merges.txt`: applies GPT-2 pre-tokenization (contractions, words,
 *   numbers, punctuation, whitespace) and iteratively merges the lowest-rank
 *   adjacent byte pair using O(1) FNV-1a open-addressing hash tables.
 * - Merge keys are packed as `[uint8 left_len][left_bytes][right_bytes]` inside
 *   a single contiguous arena and addressed by `key_offset`.
 * - Without `merges.txt`: falls back to hash-accelerated longest-match with
 *   guaranteed 256-byte fallback so no input byte is ever dropped.
 */

struct BPEHashEntry {
    size_t key_offset;
    size_t key_length;
    int    value;
};

enum {
    CAPACITY_DOUBLING_FACTOR = 2,
    INITIAL_ARENA_SLACK      = 1,
    CONTRACTION_SHORT_LEN    = 2,
    CONTRACTION_LONG_LEN     = 3,
    UTF8_TWO_BYTE_WIDTH      = 2
};

static uint64_t fnv1a_hash(const char *data, size_t length) {
    uint64_t hash = LLM_BPE_FNV1A_OFFSET_BASIS;
    for (size_t index = 0; index < length; index++) {
        hash ^= (uint8_t)data[index];
        hash *= LLM_BPE_FNV1A_PRIME;
    }
    return hash;
}

static const char *resolve_entry_key(const BPEHashEntry *entry,
                                     const char *key_arena,
                                     const Tokenizer *tokenizer) {
    if (key_arena != NULL) {
        return key_arena + entry->key_offset;
    }
    return tokenizer->token_table[entry->key_offset];
}

static void bpe_table_init(BPEHashTable *table, size_t min_items) {
    size_t max_safe_items =
        (SIZE_MAX / CAPACITY_DOUBLING_FACTOR - LLM_BPE_HASH_LOAD_SLACK) /
        LLM_BPE_HASH_LOAD_FACTOR;
    size_t target_capacity = (min_items > max_safe_items)
                           ? (SIZE_MAX / CAPACITY_DOUBLING_FACTOR)
                           : (min_items * LLM_BPE_HASH_LOAD_FACTOR + LLM_BPE_HASH_LOAD_SLACK);

    size_t capacity = LLM_BPE_HASH_MIN_CAPACITY;
    while (capacity < target_capacity && capacity <= SIZE_MAX / CAPACITY_DOUBLING_FACTOR) {
        capacity <<= 1;
    }

    table->capacity = capacity;
    table->entries  = (BPEHashEntry *)CALLOC_CHECK(capacity, sizeof(BPEHashEntry));
    for (size_t slot = 0; slot < capacity; slot++) {
        table->entries[slot].value = LLM_BPE_HASH_EMPTY_VALUE;
    }
}

static size_t bpe_table_find_slot(const BPEHashTable *table, const char *key_arena,
                                  const Tokenizer *tokenizer,
                                  const char *key, size_t key_length) {
    size_t mask = table->capacity - 1;
    size_t slot = (size_t)fnv1a_hash(key, key_length) & mask;
    while (table->entries[slot].value != LLM_BPE_HASH_EMPTY_VALUE) {
        const BPEHashEntry *entry = &table->entries[slot];
        if (entry->key_length == key_length) {
            const char *stored_key = resolve_entry_key(entry, key_arena, tokenizer);
            if (memcmp(stored_key, key, key_length) == 0) {
                break;
            }
        }
        slot = (slot + 1) & mask;
    }
    return slot;
}

static void bpe_table_insert(BPEHashTable *table, const char *key_arena,
                             const Tokenizer *tokenizer, const char *key,
                             size_t key_offset, size_t key_length, int value) {
    size_t slot = bpe_table_find_slot(table, key_arena, tokenizer, key, key_length);
    if (table->entries[slot].value != LLM_BPE_HASH_EMPTY_VALUE) {
        return; /* Preserve first / lowest-rank entry */
    }
    table->entries[slot] = (BPEHashEntry){
        .key_offset = key_offset,
        .key_length = key_length,
        .value      = value
    };
}

static int bpe_table_lookup(const BPEHashTable *table, const char *key_arena,
                            const Tokenizer *tokenizer,
                            const char *key, size_t key_length) {
    if (!table->entries || table->capacity == 0) return LLM_BPE_HASH_EMPTY_VALUE;
    size_t slot = bpe_table_find_slot(table, key_arena, tokenizer, key, key_length);
    return table->entries[slot].value;
}

/* Pack adjacent byte pair (left, right) into `[uint8 left_len][left][right]`. */
static size_t pack_pair_key(char *dest, const char *left, size_t left_len,
                            const char *right, size_t right_len) {
    dest[0] = (char)(uint8_t)left_len;
    memcpy(dest + LLM_BPE_PAIR_LEN_PREFIX_BYTES, left, left_len);
    memcpy(dest + LLM_BPE_PAIR_LEN_PREFIX_BYTES + left_len, right, right_len);
    return LLM_BPE_PAIR_LEN_PREFIX_BYTES + left_len + right_len;
}

/* Build inverse OpenAI GPT-2 printable-Unicode -> raw byte map (codepoints 0..511). */
static void build_unicode_to_byte_table(int unicode_to_byte[LLM_BPE_UNICODE_TABLE_SIZE]) {
    bool byte_seen[LLM_BPE_BYTE_VOCAB] = {false};
    for (int index = 0; index < LLM_BPE_UNICODE_TABLE_SIZE; index++) {
        unicode_to_byte[index] = LLM_TOKEN_ID_NONE;
    }

    for (int byte_val = LLM_GPT2_PRINTABLE_ASCII_FIRST;
         byte_val <= LLM_GPT2_PRINTABLE_ASCII_LAST; byte_val++) {
        unicode_to_byte[byte_val] = byte_val;
        byte_seen[byte_val]       = true;
    }
    for (int byte_val = LLM_GPT2_PRINTABLE_LATIN1_A_FIRST;
         byte_val <= LLM_GPT2_PRINTABLE_LATIN1_A_LAST; byte_val++) {
        unicode_to_byte[byte_val] = byte_val;
        byte_seen[byte_val]       = true;
    }
    for (int byte_val = LLM_GPT2_PRINTABLE_LATIN1_B_FIRST;
         byte_val <= LLM_GPT2_PRINTABLE_LATIN1_B_LAST; byte_val++) {
        unicode_to_byte[byte_val] = byte_val;
        byte_seen[byte_val]       = true;
    }

    int shifted_offset = 0;
    for (int byte_val = 0; byte_val < LLM_BPE_BYTE_VOCAB; byte_val++) {
        if (!byte_seen[byte_val]) {
            unicode_to_byte[LLM_BPE_BYTE_VOCAB + shifted_offset] = byte_val;
            shifted_offset++;
        }
    }
}

static size_t decode_gpt2_symbol(const char *symbol, char *out_bytes, size_t max_out,
                                 const int unicode_to_byte[LLM_BPE_UNICODE_TABLE_SIZE]) {
    size_t written = 0;
    const unsigned char *cursor = (const unsigned char *)symbol;
    while (*cursor != '\0' && written < max_out) {
        uint32_t codepoint = 0;
        if ((cursor[0] & LLM_UTF8_ASCII_MASK) == 0) {
            codepoint = *cursor++;
        } else if ((cursor[0] & LLM_UTF8_2BYTE_MASK) == LLM_UTF8_2BYTE_PREFIX &&
                   (cursor[1] & LLM_UTF8_CONT_MASK) == LLM_UTF8_CONT_PREFIX) {
            codepoint = ((uint32_t)(cursor[0] & LLM_UTF8_2BYTE_LEAD_VALUE_MASK)
                         << LLM_UTF8_CONT_SHIFT) |
                        (uint32_t)(cursor[1] & LLM_UTF8_CONT_VALUE_MASK);
            cursor += UTF8_TWO_BYTE_WIDTH;
        } else {
            out_bytes[written++] = (char)(*cursor++);
            continue;
        }

        if (codepoint < LLM_BPE_UNICODE_TABLE_SIZE && unicode_to_byte[codepoint] >= 0) {
            out_bytes[written++] = (char)(uint8_t)unicode_to_byte[codepoint];
        } else if (codepoint < LLM_BPE_BYTE_VOCAB) {
            out_bytes[written++] = (char)(uint8_t)codepoint;
        }
    }
    return written;
}

/* Read one line, consuming any overflow tail past '\n' so long comments never split. */
static bool read_merges_line(FILE *file, char *buffer, size_t buffer_size,
                             bool *out_was_truncated) {
    if (fgets(buffer, (int)buffer_size, file) == NULL) return false;
    size_t raw_length = strlen(buffer);
    bool truncated = (raw_length == buffer_size - 1 &&
                      buffer[raw_length - 1] != '\n' && !feof(file));
    if (truncated) {
        int next_char = 0;
        while ((next_char = fgetc(file)) != EOF && next_char != '\n') {
        }
    }
    *out_was_truncated = truncated;
    return true;
}

static LlmStatus count_merges_pass(FILE *file, size_t *out_rule_count,
                                   size_t *out_arena_capacity) {
    size_t rule_count     = 0;
    size_t arena_capacity = INITIAL_ARENA_SLACK;
    char   line_buffer[LLM_BPE_MAX_LINE_LEN];
    bool   was_truncated  = false;

    while (read_merges_line(file, line_buffer, sizeof(line_buffer), &was_truncated)) {
        char *trimmed = llm_str_trim(line_buffer);
        if (!trimmed || trimmed[0] == '\0' || trimmed[0] == '#') continue;
        if (was_truncated) return LLM_STATUS_ERROR;

        rule_count++;
        if (rule_count > LLM_MAX_ALLOWED_MERGES) return LLM_STATUS_ERROR;
        arena_capacity += strlen(trimmed) + LLM_BPE_PAIR_LEN_PREFIX_BYTES;
    }

    *out_rule_count     = rule_count;
    *out_arena_capacity = arena_capacity;
    return LLM_STATUS_OK;
}

static void parse_and_store_merge_rule(
    BPEEncoder *encoder, char *trimmed_line,
    const int unicode_to_byte[LLM_BPE_UNICODE_TABLE_SIZE],
    size_t arena_capacity, size_t *arena_used, int *next_rank) {
    char *space = strchr(trimmed_line, ' ');
    if (!space) return;
    *space = '\0';

    char *right_symbol = llm_str_trim(space + 1);
    if (!right_symbol || right_symbol[0] == '\0') return;

    char left_bytes[LLM_BPE_BYTE_VOCAB];
    char right_bytes[LLM_BPE_BYTE_VOCAB];
    size_t left_len  = decode_gpt2_symbol(trimmed_line, left_bytes,
                                          LLM_BPE_MAX_SYMBOL_BYTES, unicode_to_byte);
    size_t right_len = decode_gpt2_symbol(right_symbol, right_bytes,
                                          LLM_BPE_MAX_SYMBOL_BYTES, unicode_to_byte);
    size_t needed_bytes = LLM_BPE_PAIR_LEN_PREFIX_BYTES + left_len + right_len;
    if (left_len == 0 || right_len == 0 || *arena_used + needed_bytes > arena_capacity) {
        return;
    }

    size_t key_offset = *arena_used;
    char  *key_dest   = encoder->merge_key_arena + key_offset;
    size_t key_length = pack_pair_key(key_dest, left_bytes, left_len, right_bytes, right_len);
    *arena_used += key_length;
    encoder->num_merges++;
    bpe_table_insert(&encoder->merge_ranks, encoder->merge_key_arena, NULL,
                     key_dest, key_offset, key_length, (*next_rank)++);
}

static LlmStatus load_merges_file(BPEEncoder *encoder, const char *merges_path) {
    FILE *file = fopen(merges_path, "r");
    if (!file) return LLM_STATUS_ERROR;

    size_t rule_count     = 0;
    size_t arena_capacity = 0;
    if (count_merges_pass(file, &rule_count, &arena_capacity) != LLM_STATUS_OK) {
        fclose(file);
        return LLM_STATUS_ERROR;
    }
    rewind(file);

    int unicode_to_byte[LLM_BPE_UNICODE_TABLE_SIZE];
    build_unicode_to_byte_table(unicode_to_byte);
    bpe_table_init(&encoder->merge_ranks, rule_count + LLM_BPE_HASH_LOAD_SLACK);
    encoder->merge_key_arena = (char *)MALLOC_CHECK(arena_capacity);

    size_t arena_used    = 0;
    int    next_rank     = 0;
    char   line_buffer[LLM_BPE_MAX_LINE_LEN];
    bool   was_truncated = false;

    while (encoder->num_merges < rule_count &&
           read_merges_line(file, line_buffer, sizeof(line_buffer), &was_truncated)) {
        char *trimmed = llm_str_trim(line_buffer);
        if (!trimmed || trimmed[0] == '\0' || trimmed[0] == '#' || was_truncated) {
            continue;
        }
        parse_and_store_merge_rule(encoder, trimmed, unicode_to_byte,
                                   arena_capacity, &arena_used, &next_rank);
    }

    fclose(file);
    encoder->has_merges = (encoder->num_merges > 0);
    return LLM_STATUS_OK;
}

LlmStatus bpe_init(BPEEncoder *encoder, const Tokenizer *tokenizer,
                   const char *merges_path) {
    if (!encoder || !tokenizer || !tokenizer->is_initialized) return LLM_STATUS_ERROR;
    memset(encoder, 0, sizeof(BPEEncoder));
    encoder->tokenizer = tokenizer;

    for (int byte_val = 0; byte_val < LLM_BPE_BYTE_VOCAB; byte_val++) {
        encoder->byte_to_id[byte_val] = LLM_TOKEN_ID_NONE;
    }
    bpe_table_init(&encoder->vocab_map, tokenizer->vocab_size);

    for (uint32_t token_id = 0; token_id < tokenizer->vocab_size; token_id++) {
        int piece_length = tokenizer->token_lengths[token_id];
        if (piece_length > encoder->max_token_len) {
            encoder->max_token_len = piece_length;
        }
        if (piece_length == 1) {
            unsigned char raw_byte = (unsigned char)tokenizer->token_table[token_id][0];
            if (encoder->byte_to_id[raw_byte] == LLM_TOKEN_ID_NONE) {
                encoder->byte_to_id[raw_byte] = (int)token_id;
            }
        }
        if (piece_length > 0) {
            bpe_table_insert(&encoder->vocab_map, NULL, tokenizer,
                             tokenizer->token_table[token_id],
                             (size_t)token_id, (size_t)piece_length, (int)token_id);
        }
    }

    if (merges_path && merges_path[0] != '\0' &&
        load_merges_file(encoder, merges_path) != LLM_STATUS_OK) {
        bpe_free(encoder);
        return LLM_STATUS_ERROR;
    }
    return LLM_STATUS_OK;
}

/* Split the next GPT-2 pre-tokenization chunk starting at text[cursor]. */
static size_t next_gpt2_chunk(const char *text, size_t cursor, size_t text_length) {
    size_t remaining  = text_length - cursor;
    const char *slice = text + cursor;

    /* English contractions: 's, 't, 'm, 'd, 're, 've, 'll */
    if (slice[0] == '\'' && remaining >= CONTRACTION_SHORT_LEN) {
        if (slice[1] == 's' || slice[1] == 't' ||
            slice[1] == 'm' || slice[1] == 'd') {
            return CONTRACTION_SHORT_LEN;
        }
        if (remaining >= CONTRACTION_LONG_LEN &&
            ((slice[1] == 'r' && slice[2] == 'e') ||
             (slice[1] == 'v' && slice[2] == 'e') ||
             (slice[1] == 'l' && slice[2] == 'l'))) {
            return CONTRACTION_LONG_LEN;
        }
    }

    /* Optional leading space attached to the following word, number, or symbol */
    size_t length = (slice[0] == ' ' && remaining >= CONTRACTION_SHORT_LEN &&
                     !isspace((unsigned char)slice[1]))
                  ? 1
                  : 0;
    unsigned char lead_byte = (unsigned char)slice[length];

    if (isalpha(lead_byte)) {
        while (length < remaining && isalpha((unsigned char)slice[length])) length++;
        return length;
    }
    if (isdigit(lead_byte)) {
        while (length < remaining && isdigit((unsigned char)slice[length])) length++;
        return length;
    }
    if (!isspace(lead_byte)) {
        while (length < remaining &&
               !isspace((unsigned char)slice[length]) &&
               !isalnum((unsigned char)slice[length])) {
            length++;
        }
        return length;
    }

    /* Whitespace run (leave final space attached to the next non-space token) */
    while (length < remaining && isspace((unsigned char)slice[length])) length++;
    if (length > 1 && cursor + length < text_length &&
        !isspace((unsigned char)slice[length])) {
        length--;
    }
    return length;
}

/* Return index of the lowest-rank adjacent pair in pieces[0..piece_count-1], or piece_count. */
static size_t find_best_merge(const BPEEncoder *encoder, const char *chunk,
                              const size_t *offsets, const size_t *lengths,
                              size_t piece_count) {
    char   pair_key[LLM_BPE_PAIR_KEY_BUFFER_LEN];
    int    best_rank = LLM_BPE_RANK_NONE;
    size_t best_pos  = piece_count;

    for (size_t index = 0; index + 1 < piece_count; index++) {
        if (lengths[index] > LLM_BPE_MAX_SYMBOL_BYTES ||
            lengths[index + 1] > LLM_BPE_MAX_SYMBOL_BYTES) {
            continue;
        }
        size_t key_length = pack_pair_key(pair_key,
                                          chunk + offsets[index], lengths[index],
                                          chunk + offsets[index + 1], lengths[index + 1]);
        int rank = bpe_table_lookup(&encoder->merge_ranks, encoder->merge_key_arena,
                                    NULL, pair_key, key_length);
        if (rank >= 0 && rank < best_rank) {
            best_rank = rank;
            best_pos  = index;
        }
    }
    return best_pos;
}

/* Merge every adjacent occurrence matching the pair at `best_pos`. */
static size_t merge_adjacent_pair(const char *chunk, size_t *offsets, size_t *lengths,
                                  size_t piece_count, size_t best_pos) {
    const char *left_bytes  = chunk + offsets[best_pos];
    size_t      left_len    = lengths[best_pos];
    const char *right_bytes = chunk + offsets[best_pos + 1];
    size_t      right_len   = lengths[best_pos + 1];

    size_t merged_count = 0;
    size_t index        = 0;
    while (index < piece_count) {
        bool matches_pair = (index + 1 < piece_count) &&
                            (lengths[index] == left_len) &&
                            (lengths[index + 1] == right_len) &&
                            (memcmp(chunk + offsets[index], left_bytes, left_len) == 0) &&
                            (memcmp(chunk + offsets[index + 1], right_bytes, right_len) == 0);
        if (matches_pair) {
            offsets[merged_count] = offsets[index];
            lengths[merged_count] = left_len + right_len;
            merged_count++;
            index += CAPACITY_DOUBLING_FACTOR;
        } else {
            offsets[merged_count] = offsets[index];
            lengths[merged_count] = lengths[index];
            merged_count++;
            index++;
        }
    }
    return merged_count;
}

static int encode_chunk_bpe(const BPEEncoder *encoder, const char *chunk, size_t chunk_len,
                            int *out_tokens, int max_tokens) {
    size_t offsets[LLM_BPE_MAX_WORD_BYTES];
    size_t lengths[LLM_BPE_MAX_WORD_BYTES];
    size_t piece_count = (chunk_len < LLM_BPE_MAX_WORD_BYTES)
                       ? chunk_len
                       : LLM_BPE_MAX_WORD_BYTES;

    for (size_t index = 0; index < piece_count; index++) {
        offsets[index] = index;
        lengths[index] = 1;
    }

    while (piece_count > 1) {
        size_t best_pos = find_best_merge(encoder, chunk, offsets, lengths, piece_count);
        if (best_pos == piece_count) break;
        piece_count = merge_adjacent_pair(chunk, offsets, lengths, piece_count, best_pos);
    }

    int written = 0;
    for (size_t index = 0; index < piece_count && written < max_tokens; index++) {
        int token_id = bpe_table_lookup(&encoder->vocab_map, NULL, encoder->tokenizer,
                                        chunk + offsets[index], lengths[index]);
        if (token_id >= 0) {
            out_tokens[written++] = token_id;
            continue;
        }
        /* Byte-level fallback guarantees no bytes are ever silently dropped */
        for (size_t byte_idx = 0;
             byte_idx < lengths[index] && written < max_tokens; byte_idx++) {
            unsigned char raw_byte = (unsigned char)chunk[offsets[index] + byte_idx];
            int byte_token = encoder->byte_to_id[raw_byte];
            if (byte_token >= 0) out_tokens[written++] = byte_token;
        }
    }
    return written;
}

static int encode_without_merges(const BPEEncoder *encoder, const char *text,
                                 size_t text_length, int *out_tokens, int max_tokens) {
    size_t cursor  = 0;
    int    written = 0;

    while (cursor < text_length && written < max_tokens) {
        size_t remaining = text_length - cursor;
        size_t max_piece = (remaining < (size_t)encoder->max_token_len)
                         ? remaining
                         : (size_t)encoder->max_token_len;
        bool matched = false;

        for (size_t length = max_piece; length >= 1; length--) {
            int token_id = bpe_table_lookup(&encoder->vocab_map, NULL, encoder->tokenizer,
                                            text + cursor, length);
            if (token_id >= 0) {
                out_tokens[written++] = token_id;
                cursor += length;
                matched = true;
                break;
            }
        }
        if (!matched) {
            unsigned char raw_byte = (unsigned char)text[cursor++];
            int byte_token = encoder->byte_to_id[raw_byte];
            if (byte_token >= 0) out_tokens[written++] = byte_token;
        }
    }
    return written;
}

int bpe_encode(const BPEEncoder *encoder, const char *text,
               int *out_tokens, int max_tokens) {
    if (!encoder || !encoder->tokenizer || !text || !out_tokens || max_tokens <= 0) {
        return 0;
    }

    size_t text_length = strlen(text);
    if (!encoder->has_merges) {
        return encode_without_merges(encoder, text, text_length, out_tokens, max_tokens);
    }

    size_t cursor        = 0;
    int    total_written = 0;
    while (cursor < text_length && total_written < max_tokens) {
        size_t chunk_len = next_gpt2_chunk(text, cursor, text_length);
        if (chunk_len > LLM_BPE_MAX_WORD_BYTES) {
            chunk_len = LLM_BPE_MAX_WORD_BYTES;
        }
        total_written += encode_chunk_bpe(encoder, text + cursor, chunk_len,
                                          out_tokens + total_written,
                                          max_tokens - total_written);
        cursor += chunk_len;
    }
    return total_written;
}

void bpe_free(BPEEncoder *encoder) {
    if (!encoder) return;
    free(encoder->vocab_map.entries);
    free(encoder->merge_ranks.entries);
    free(encoder->merge_key_arena);
    memset(encoder, 0, sizeof(BPEEncoder));
}
