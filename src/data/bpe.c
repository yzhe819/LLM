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
 * - Merge keys are packed as `[uint8 len_a][bytes_a][bytes_b]` inside a single
 *   contiguous arena (1 allocation instead of ~50k per-merge mallocs).
 * - Without `merges.txt`: falls back to hash-accelerated longest-match with
 *   guaranteed 256-byte fallback so no input byte is ever dropped.
 */

static uint64_t fnv1a_hash(const char *data, size_t len) {
    uint64_t h = LLM_BPE_FNV_OFFSET;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)data[i];
        h *= LLM_BPE_FNV_PRIME;
    }
    return h;
}

static void ht_init(BPEHashTable *ht, size_t min_items) {
    size_t target = (min_items > SIZE_MAX / 4)
                  ? (SIZE_MAX / 2)
                  : (min_items * 2 + LLM_BPE_HT_SLACK);
    size_t cap = LLM_BPE_HT_MIN_CAP;
    while (cap < target && cap <= SIZE_MAX / 2) {
        cap <<= 1;
    }

    ht->capacity = cap;
    ht->entries  = (BPEHashEntry *)CALLOC_CHECK(cap, sizeof(BPEHashEntry));
    for (size_t i = 0; i < cap; i++) {
        ht->entries[i].val = -1;
    }
}

static size_t ht_find_slot(const BPEHashTable *ht, const char *key, uint32_t len) {
    size_t mask = ht->capacity - 1;
    size_t idx  = (size_t)fnv1a_hash(key, len) & mask;
    while (ht->entries[idx].val != -1) {
        if (ht->entries[idx].len == len && memcmp(ht->entries[idx].key, key, len) == 0) {
            break;
        }
        idx = (idx + 1) & mask;
    }
    return idx;
}

static void ht_insert(BPEHashTable *ht, const char *key, uint32_t len, int32_t val) {
    size_t idx = ht_find_slot(ht, key, len);
    if (ht->entries[idx].val != -1) return; /* Keep first / lowest rank */
    ht->entries[idx] = (BPEHashEntry){key, len, val};
}

static int32_t ht_lookup(const BPEHashTable *ht, const char *key, uint32_t len) {
    if (!ht->entries || ht->capacity == 0) return -1;
    return ht->entries[ht_find_slot(ht, key, len)].val;
}

/* Pack adjacent byte pair (a, b) into `[uint8 len_a][a][b]` lookup key. */
static uint32_t pack_pair_key(char *dst, const char *a, size_t na, const char *b, size_t nb) {
    dst[0] = (char)(uint8_t)na;
    memcpy(dst + 1, a, na);
    memcpy(dst + 1 + na, b, nb);
    return (uint32_t)(1 + na + nb);
}

/* Inverse OpenAI GPT-2 printable-Unicode -> raw byte table (codepoints 0..511). */
static void build_unicode_to_byte(int table[LLM_BPE_UNICODE_TABLE_SIZE]) {
    int seen[LLM_BPE_BYTE_VOCAB] = {0};
    for (int i = 0; i < LLM_BPE_UNICODE_TABLE_SIZE; i++) {
        table[i] = -1;
    }
    for (int b = '!';  b <= '~';  b++) { table[b] = b; seen[b] = 1; }
    for (int b = 0xA1; b <= 0xAC; b++) { table[b] = b; seen[b] = 1; }
    for (int b = 0xAE; b <= 0xFF; b++) { table[b] = b; seen[b] = 1; }

    int extra = 0;
    for (int b = 0; b < LLM_BPE_BYTE_VOCAB; b++) {
        if (!seen[b]) {
            table[LLM_BPE_BYTE_VOCAB + extra] = b;
            extra++;
        }
    }
}

static size_t decode_gpt2_symbol(const char *sym, char *out, size_t max_out,
                                 const int unicode_to_byte[LLM_BPE_UNICODE_TABLE_SIZE]) {
    size_t written = 0;
    const unsigned char *p = (const unsigned char *)sym;
    while (*p && written < max_out) {
        uint32_t cp = 0;
        if ((*p & 0x80U) == 0) {
            cp = *p++;
        } else if ((*p & 0xE0U) == 0xC0U && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1FU) << 6) | (uint32_t)(p[1] & 0x3FU);
            p += 2;
        } else {
            out[written++] = (char)(*p++);
            continue;
        }

        if (cp < LLM_BPE_UNICODE_TABLE_SIZE && unicode_to_byte[cp] >= 0) {
            out[written++] = (char)(uint8_t)unicode_to_byte[cp];
        } else if (cp < LLM_BPE_BYTE_VOCAB) {
            out[written++] = (char)(uint8_t)cp;
        }
    }
    return written;
}

static int load_merges_file(BPEEncoder *bpe, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;

    int unicode_to_byte[LLM_BPE_UNICODE_TABLE_SIZE];
    build_unicode_to_byte(unicode_to_byte);

    /* Pass 1: count valid merge rules & bound total arena bytes */
    size_t count = 0;
    size_t arena_cap = 1;
    char line[LLM_MAX_CONFIG_LINE_LEN];
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        count++;
        if (count > LLM_MAX_ALLOWED_MERGES) {
            fclose(fp);
            return -1;
        }
        arena_cap += strlen(line) + 1;
    }
    rewind(fp);

    /* Pass 2: decode each merge pair into the single contiguous arena */
    ht_init(&bpe->merge_ranks, count + LLM_BPE_HT_SLACK);
    bpe->merge_key_arena = (char *)MALLOC_CHECK(arena_cap);

    size_t used = 0;
    int32_t rank = 0;
    while (fgets(line, sizeof(line), fp) != NULL && bpe->num_merges < count) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char *sp = strchr(line, ' ');
        if (!sp) continue;
        *sp = '\0';

        char *sym2 = sp + 1;
        size_t l2 = strlen(sym2);
        while (l2 > 0 && (sym2[l2 - 1] == '\n' || sym2[l2 - 1] == '\r' || sym2[l2 - 1] == ' ')) {
            sym2[--l2] = '\0';
        }

        char left[LLM_BPE_BYTE_VOCAB];
        char right[LLM_BPE_BYTE_VOCAB];
        size_t n1 = decode_gpt2_symbol(line, left, LLM_BPE_MAX_SYMBOL_BYTES, unicode_to_byte);
        size_t n2 = decode_gpt2_symbol(sym2, right, LLM_BPE_MAX_SYMBOL_BYTES, unicode_to_byte);
        if (n1 == 0 || n2 == 0 || used + 1 + n1 + n2 > arena_cap) continue;

        char *key = bpe->merge_key_arena + used;
        uint32_t key_len = pack_pair_key(key, left, n1, right, n2);
        used += key_len;
        bpe->num_merges++;
        ht_insert(&bpe->merge_ranks, key, key_len, rank++);
    }

    fclose(fp);
    bpe->has_merges = (bpe->num_merges > 0);
    return 0;
}

int bpe_init(BPEEncoder *bpe, const Tokenizer *tok, const char *merges_path) {
    if (!bpe || !tok || !tok->init_ok) return -1;
    memset(bpe, 0, sizeof(BPEEncoder));
    bpe->tok = tok;

    for (int i = 0; i < LLM_BPE_BYTE_VOCAB; i++) {
        bpe->byte_to_id[i] = -1;
    }
    ht_init(&bpe->vocab_map, tok->vocab_size);

    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        int len = tok->token_lengths[i];
        if (len > bpe->max_token_len) bpe->max_token_len = len;
        if (len == 1) {
            unsigned char byte_val = (unsigned char)tok->token_table[i][0];
            if (bpe->byte_to_id[byte_val] == -1) {
                bpe->byte_to_id[byte_val] = (int)i;
            }
        }
        if (len > 0) {
            ht_insert(&bpe->vocab_map, tok->token_table[i], (uint32_t)len, (int32_t)i);
        }
    }

    if (merges_path && merges_path[0] && load_merges_file(bpe, merges_path) != 0) {
        bpe_free(bpe);
        return -1;
    }
    return 0;
}

/* Split the next GPT-2 pre-tokenization chunk starting at text[pos]. */
static size_t next_gpt2_chunk(const char *text, size_t pos, size_t text_len) {
    size_t rem = text_len - pos;
    const char *s = text + pos;

    /* English contractions: 's, 't, 'm, 'd, 're, 've, 'll */
    if (s[0] == '\'' && rem >= 2) {
        if (s[1] == 's' || s[1] == 't' || s[1] == 'm' || s[1] == 'd') return 2;
        if (rem >= 3 && ((s[1] == 'r' && s[2] == 'e') ||
                         (s[1] == 'v' && s[2] == 'e') ||
                         (s[1] == 'l' && s[2] == 'l'))) {
            return 3;
        }
    }

    /* Optional leading space attached to the following word/number/symbol */
    size_t i = (s[0] == ' ' && rem >= 2 && !isspace((unsigned char)s[1])) ? 1 : 0;
    unsigned char first = (unsigned char)s[i];

    if (isalpha(first)) {
        while (i < rem && isalpha((unsigned char)s[i])) i++;
        return i;
    }
    if (isdigit(first)) {
        while (i < rem && isdigit((unsigned char)s[i])) i++;
        return i;
    }
    if (!isspace(first)) {
        while (i < rem && !isspace((unsigned char)s[i]) && !isalnum((unsigned char)s[i])) i++;
        return i;
    }

    /* Whitespace run (leave final space attached to the next non-space token) */
    while (i < rem && isspace((unsigned char)s[i])) i++;
    if (i > 1 && pos + i < text_len && !isspace((unsigned char)s[i])) i--;
    return i;
}

/* Return index of the lowest-rank adjacent pair in pieces[0..n-1], or `n` if none. */
static size_t find_best_merge(const BPEEncoder *bpe, const char *chunk,
                              const size_t *offsets, const size_t *lengths, size_t n) {
    char key[LLM_BPE_PAIR_KEY_BUF_LEN];
    int32_t best_rank = LLM_BPE_RANK_NONE;
    size_t best_pos = n;

    for (size_t i = 0; i + 1 < n; i++) {
        if (lengths[i] > LLM_BPE_MAX_SYMBOL_BYTES || lengths[i + 1] > LLM_BPE_MAX_SYMBOL_BYTES) {
            continue;
        }
        uint32_t key_len = pack_pair_key(key,
                                         chunk + offsets[i], lengths[i],
                                         chunk + offsets[i + 1], lengths[i + 1]);
        int32_t rank = ht_lookup(&bpe->merge_ranks, key, key_len);
        if (rank >= 0 && rank < best_rank) {
            best_rank = rank;
            best_pos = i;
        }
    }
    return best_pos;
}

/* Merge every adjacent occurrence matching the pair at `best_pos`. Returns new piece count. */
static size_t merge_pair(const char *chunk, size_t *offsets, size_t *lengths,
                         size_t n, size_t best_pos) {
    const char *first  = chunk + offsets[best_pos];
    size_t      len1   = lengths[best_pos];
    const char *second = chunk + offsets[best_pos + 1];
    size_t      len2   = lengths[best_pos + 1];

    size_t out_n = 0;
    size_t i = 0;
    while (i < n) {
        int matches = (i + 1 < n) &&
                      (lengths[i] == len1) &&
                      (lengths[i + 1] == len2) &&
                      (memcmp(chunk + offsets[i], first, len1) == 0) &&
                      (memcmp(chunk + offsets[i + 1], second, len2) == 0);
        if (matches) {
            offsets[out_n] = offsets[i];
            lengths[out_n] = len1 + len2;
            out_n++;
            i += 2;
        } else {
            offsets[out_n] = offsets[i];
            lengths[out_n] = lengths[i];
            out_n++;
            i++;
        }
    }
    return out_n;
}

static int encode_chunk_bpe(const BPEEncoder *bpe, const char *chunk, size_t len,
                            int *out_tokens, int max_tokens) {
    size_t offsets[LLM_BPE_MAX_WORD_LEN];
    size_t lengths[LLM_BPE_MAX_WORD_LEN];
    size_t n = (len < LLM_BPE_MAX_WORD_LEN) ? len : LLM_BPE_MAX_WORD_LEN;

    for (size_t i = 0; i < n; i++) {
        offsets[i] = i;
        lengths[i] = 1;
    }

    while (n > 1) {
        size_t best_pos = find_best_merge(bpe, chunk, offsets, lengths, n);
        if (best_pos == n) break;
        n = merge_pair(chunk, offsets, lengths, n, best_pos);
    }

    int written = 0;
    for (size_t i = 0; i < n && written < max_tokens; i++) {
        int32_t tid = ht_lookup(&bpe->vocab_map, chunk + offsets[i], (uint32_t)lengths[i]);
        if (tid >= 0) {
            out_tokens[written++] = tid;
            continue;
        }
        /* Byte-level fallback guarantees no bytes are ever silently dropped */
        for (size_t j = 0; j < lengths[i] && written < max_tokens; j++) {
            int bid = bpe->byte_to_id[(unsigned char)chunk[offsets[i] + j]];
            if (bid >= 0) out_tokens[written++] = bid;
        }
    }
    return written;
}

int bpe_encode(const BPEEncoder *bpe, const char *text, int *out_tokens, int max_tokens) {
    if (!bpe || !bpe->tok || !text || !out_tokens || max_tokens <= 0) return 0;

    size_t text_len = strlen(text);
    size_t pos = 0;
    int total = 0;

    if (bpe->has_merges) {
        while (pos < text_len && total < max_tokens) {
            size_t clen = next_gpt2_chunk(text, pos, text_len);
            if (clen > LLM_BPE_MAX_WORD_LEN) clen = LLM_BPE_MAX_WORD_LEN;
            total += encode_chunk_bpe(bpe, text + pos, clen,
                                      out_tokens + total, max_tokens - total);
            pos += clen;
        }
        return total;
    }

    /* Without merges.txt: hash-accelerated longest-match + 256-byte fallback */
    while (pos < text_len && total < max_tokens) {
        size_t rem = text_len - pos;
        size_t max_l = (rem < (size_t)bpe->max_token_len) ? rem : (size_t)bpe->max_token_len;
        int matched = 0;

        for (size_t l = max_l; l >= 1; l--) {
            int32_t tid = ht_lookup(&bpe->vocab_map, text + pos, (uint32_t)l);
            if (tid >= 0) {
                out_tokens[total++] = tid;
                pos += l;
                matched = 1;
                break;
            }
        }
        if (!matched) {
            int bid = bpe->byte_to_id[(unsigned char)text[pos++]];
            if (bid >= 0) out_tokens[total++] = bid;
        }
    }
    return total;
}

void bpe_free(BPEEncoder *bpe) {
    if (!bpe) return;
    free(bpe->vocab_map.entries);
    free(bpe->merge_ranks.entries);
    free(bpe->merge_key_arena);
    memset(bpe, 0, sizeof(BPEEncoder));
}
