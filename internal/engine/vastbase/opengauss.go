//
//  Copyright 2026 The InfiniFlow Authors. All Rights Reserved.
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
//

package vastbase

import (
	"context"
	"database/sql"
	"fmt"
	"maps"
	"slices"
	"strings"

	"ragflow/internal/engine/types"
	"ragflow/internal/server/config"
	"ragflow/internal/tokenizer"

	_ "gitcode.com/opengauss/openGauss-connector-go-pq"
	"github.com/lib/pq"
)

// NewOpenGaussEngine connects to a DataVec database using native openGauss authentication.
func NewOpenGaussEngine(cfg config.OpenGaussConfig) (*Engine, error) {
	if err := validateIdentifier(cfg.Schema); err != nil {
		return nil, fmt.Errorf("opengauss schema: %w", err)
	}
	dsn := connectionString(cfg.Host, cfg.Port, cfg.User, cfg.Password, cfg.Database, cfg.SSLMode)
	dsn += " search_path=" + quoteDSNValue(quoteIdent(cfg.Schema))
	return connectEngine("opengauss", "opengauss", dsn, cfg.Database, "A", "OPENGAUSS")
}

func (e *Engine) isOpenGauss() bool { return e.engineType == "opengauss" }

func (e *Engine) checkDataVec(ctx context.Context) error {
	var schema sql.NullString
	var mode, encoding string
	var vector, bm25, hnsw bool
	err := e.db.QueryRowContext(ctx, `SELECT current_schema(), datcompatibility, getdatabaseencoding(),
 EXISTS (SELECT 1 FROM pg_type WHERE typname='vector'),
 EXISTS (SELECT 1 FROM pg_am WHERE amname='bm25'),
 EXISTS (SELECT 1 FROM pg_am WHERE amname='hnsw')
 FROM pg_database WHERE datname=current_database()`).Scan(&schema, &mode, &encoding, &vector, &bm25, &hnsw)
	if err != nil {
		return fmt.Errorf("opengauss: checking DataVec: %w", err)
	}
	if !schema.Valid || schema.String == "" {
		return fmt.Errorf("opengauss: configured schema is missing or inaccessible")
	}
	if encoding != "UTF8" {
		return fmt.Errorf("opengauss requires a UTF8 database (encoding=%s)", encoding)
	}
	if mode != "A" || !vector || !bm25 || !hnsw {
		return fmt.Errorf("opengauss requires an A-mode DataVec database (mode=%s vector=%t bm25=%t hnsw=%t)", mode, vector, bm25, hnsw)
	}
	return nil
}

var chunkBM25Fields = append(slices.Clone(fullTextFields), "entity_kwd", "from_entity_kwd", "to_entity_kwd", "content_with_weight")

func bm25Fields(kind string) []string {
	switch kind {
	case "memory":
		return []string{"tokenized_content_ltks"}
	case "skill":
		return skillFullTextFields
	default:
		return chunkBM25Fields
	}
}

func (e *Engine) bm25IndexesExist(ctx context.Context, table string, fields []string) (bool, error) {
	args := []interface{}{table}
	for _, field := range fields {
		args = append(args, regularIndexName(table, field+"_bm25"))
	}
	var count int
	err := e.db.QueryRowContext(ctx, "SELECT count(*) FROM pg_indexes WHERE schemaname=current_schema() AND tablename=$1 AND indexname IN ("+placeholderList(len(fields), 1)+")", args...).Scan(&count)
	return count == len(fields), err
}

// Ensure indexes on existing tables before a query first uses a new field.
func (e *Engine) ensureBM25Indexes(ctx context.Context, table string, fields []string) error {
	ready, err := e.bm25IndexesExist(ctx, table, fields)
	if ready || err != nil {
		return err
	}
	for _, field := range fields {
		if err := e.ensureBM25Index(ctx, table, field); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) ensureBM25Index(ctx context.Context, table, field string) error {
	index := regularIndexName(table, field+"_bm25")
	return e.withDDLLock(ctx, index, func() (bool, error) { return e.indexExists(ctx, table, index) }, func() error {
		_, err := e.db.ExecContext(ctx, fmt.Sprintf("CREATE INDEX IF NOT EXISTS %s ON %s USING bm25 ((%s::text))", quoteIdent(index), quoteIdent(table), quoteIdent(field)))
		return err
	})
}

// Each score operator needs its own ordered index scan. Combine the weighted
// hits by primary key before projecting document fields or limiting candidates.
func (e *Engine) bm25Scan(ctx context.Context, table, kind string, output []string, filter string, filterArgs []interface{}, text *types.MatchTextExpr, args *sqlArgs) (string, error) {
	fields, weights := parseFullTextFields(text)
	if len(fields) == 0 {
		switch kind {
		case "skill":
			fields = slices.Clone(skillFullTextFields)
		case "memory":
			fields = bm25Fields(kind)
		default:
			fields = []string{"content_ltks"}
		}
		weights = make([]string, len(fields))
		for i := range weights {
			weights[i] = "1"
		}
	}
	keys := identifierColumn(kind)
	if kind == "chunk" {
		keys = "kb_id, id"
	}
	for i, field := range fields {
		if kind == "skill" && !strings.HasSuffix(field, "_tks") {
			field += "_tks"
		}
		if kind == "memory" && field == "content" {
			field = "tokenized_content_ltks"
		}
		if !slices.Contains(bm25Fields(kind), field) {
			return "", fmt.Errorf("opengauss: no BM25 index for %s field %q", kind, field)
		}
		fields[i] = field
	}
	if err := e.ensureBM25Indexes(ctx, table, fields); err != nil {
		return "", err
	}
	query := fullTextQuery(text)
	if kind == "skill" {
		// Skill APIs pass the original query; skill token columns store RAG tokens.
		if tokens, err := tokenizer.Tokenize(query); err == nil {
			query = tokens
		}
	}
	var branches []string
	for i, field := range fields {
		predicate := args.embedFilter(filter, filterArgs)
		score := fmt.Sprintf("%s::text <&> $%d::text", quoteIdent(field), args.add(query))
		if len(fields) == 1 {
			return fmt.Sprintf("SELECT %s, (%s) * %s AS _score FROM %s WHERE %s ORDER BY %s DESC OFFSET 0", selectFieldsSQL(output), score, weights[i], quoteIdent(table), predicate, score), nil
		}
		branch := fmt.Sprintf("SELECT %s, raw_score * %s AS score FROM (SELECT %s, %s AS raw_score FROM %s WHERE %s ORDER BY %s DESC OFFSET 0) AS hits", keys, weights[i], keys, score, quoteIdent(table), predicate, score)
		branches = append(branches, branch)
	}
	fieldsSQL := make([]string, len(output))
	for i, field := range output {
		fieldsSQL[i] = "d." + quoteIdent(field)
		if field == "*" {
			fieldsSQL[i] = "d.*"
		}
	}
	return fmt.Sprintf("SELECT %s, hits._score FROM %s d JOIN (SELECT %s, sum(score)::float8 AS _score FROM (%s) AS terms GROUP BY %s) hits USING (%s) ORDER BY hits._score DESC, %s",
		strings.Join(fieldsSQL, ", "), quoteIdent(table), keys, strings.Join(branches, " UNION ALL "), keys, keys, keys), nil
}

// A nonempty delimiter-joined list cannot begin with three hashes followed by
// a brace: a leading hash element followed by a separator has at least four hashes.
const openGaussArrayPrefix = "###"

func openGaussKeywordField(field string) bool {
	return fieldKeyword(field) || field == "source_doc_ids" || field == "source_chunk_ids"
}

func encodeOpenGaussKeywords(value any) (any, error) {
	items, list := interfaceSlice(value)
	if !list {
		if value == "" {
			return "", nil
		}
		items = []any{value}
	}
	words := make(pq.StringArray, 0, len(items))
	needsArray := false
	for _, item := range items {
		word := stringValue(item)
		if word == "" {
			return nil, fmt.Errorf("opengauss: empty keyword element")
		}
		words = append(words, word)
		needsArray = needsArray || strings.Contains(word, "#")
	}
	if needsArray {
		literal, err := words.Value()
		if err != nil {
			return nil, err
		}
		return openGaussArrayPrefix + literal.(string), nil
	}
	return strings.Join(words, keywordSeparator), nil
}

// Recover element boundaries for both array literals and ordinary joined lists.
func openGaussKeywordArray(field string) string {
	col := quoteIdent(field)
	return fmt.Sprintf("CASE WHEN left(%[1]s,4) = '###{' THEN substr(%[1]s,4)::text[] ELSE COALESCE(string_to_array(%[1]s,'###'),ARRAY[]::text[]) END", col)
}

// openGaussKeywordUpdates applies list edits inside the scoped UPDATE so concurrent
// edits cannot overwrite one another between a separate read and write.
func openGaussKeywordUpdates(values map[string]interface{}, columns map[string]columnMeta) ([]string, []interface{}, error) {
	expressions := map[string]string{}
	args := &sqlArgs{}
	for _, operation := range []string{"remove", "add"} {
		raw, present := values[operation]
		if !present {
			continue
		}
		changes, ok := raw.(map[string]interface{})
		if !ok {
			if _, reset := raw.(string); reset && operation == "remove" {
				continue
			}
			return nil, nil, fmt.Errorf("opengauss: %s requires a field map", operation)
		}
		for _, field := range slices.Sorted(maps.Keys(changes)) {
			switch field {
			case "source_id", "important_kwd", "question_kwd", "tag_kwd", "entities_kwd":
			default:
				return nil, nil, fmt.Errorf("opengauss: %s is not a list field", field)
			}
			if _, ok := columns[field]; !ok {
				return nil, nil, fmt.Errorf("opengauss: unknown list field %q", field)
			}
			if _, ok := values[field]; ok || values["remove"] == field {
				return nil, nil, fmt.Errorf("opengauss: conflicting updates to %s", field)
			}
			item, ok := changes[field].(string)
			if !ok || item == "" {
				return nil, nil, fmt.Errorf("opengauss: invalid list element for %s", field)
			}
			array := expressions[field]
			if array == "" {
				array = openGaussKeywordArray(field)
			}
			param := fmt.Sprintf("$%d::text", args.add(item))
			if operation == "remove" {
				array = "array_remove(" + array + "," + param + ")"
			} else {
				array = "CASE WHEN " + param + " = ANY(" + array + ") THEN " + array + " ELSE array_append(" + array + "," + param + ") END"
			}
			expressions[field] = array
		}
	}
	var assignments []string
	for _, field := range slices.Sorted(maps.Keys(expressions)) {
		assignments = append(assignments, fmt.Sprintf("%s = CASE WHEN array_length(%s,1) > 0 THEN '###' || (%s)::text ELSE '' END", quoteIdent(field), expressions[field], expressions[field]))
	}
	return assignments, args.values, nil
}

func dataVecRank(kind string) string {
	if kind == "chunk" {
		return "(_score + COALESCE(pagerank_fea, 0))"
	}
	return "_score"
}

// The candidate CTE is shared by the page and total. The LEFT JOIN retains
// the total even when the requested offset is beyond the last candidate.
func (e *Engine) dataVecPage(ctx context.Context, kind, scan string, args []interface{}, offset, limit, topN int, bm25 bool) ([]map[string]interface{}, int64, error) {
	tx, err := e.db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true})
	if err != nil {
		return nil, 0, err
	}
	defer tx.Rollback()
	if bm25 {
		if _, err = tx.ExecContext(ctx, "SET LOCAL enable_seqscan = off"); err != nil {
			return nil, 0, err
		}
	}
	order := dataVecRank(kind) + " DESC, " + identifierColumn(kind)
	if kind == "chunk" {
		order += ", kb_id"
	}
	ranked := "SELECT * FROM (" + scan + ") AS hits ORDER BY " + order
	if topN > 0 {
		ranked += fmt.Sprintf(" LIMIT %d", topN)
	}
	query := fmt.Sprintf("WITH ranked AS (%s) SELECT page.*, totals.__total FROM (SELECT count(*) AS __total FROM ranked) totals LEFT JOIN (SELECT * FROM ranked ORDER BY %s LIMIT %d OFFSET %d) page ON TRUE ORDER BY %s", ranked, order, limit, offset, order)
	rows, err := queryRowsTx(ctx, tx, query, args...)
	if err != nil {
		return nil, 0, err
	}
	if len(rows) == 0 {
		return nil, 0, fmt.Errorf("opengauss: page query returned no count")
	}
	total, ok := rows[0]["__total"].(int64)
	if !ok {
		return nil, 0, fmt.Errorf("opengauss: unexpected count type %T", rows[0]["__total"])
	}
	if rows[0][identifierColumn(kind)] == nil {
		return nil, total, nil
	}
	for _, row := range rows {
		delete(row, "__total")
	}
	return e.decodeRows(rows, kind), total, nil
}
