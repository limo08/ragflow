//go:build integration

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
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"ragflow/internal/engine/types"
	"ragflow/internal/server/config"
)

// Run against a live Vastbase G100 instance:
//
//	RAGFLOW_TEST_VASTBASE_HOST=... go test -tags integration ./internal/engine/vastbase/
//
// DBCOMPATIBILITY selects the server mode under test — the ParadeDB bm25 path
// (B) or the GIN to_tsvector path (PG). B is the default: it is the only mode
// the Python connector verified end to end.
func vbITEnvOr(name, fallback string) string {
	if value := strings.TrimSpace(os.Getenv(name)); value != "" {
		return value
	}
	return fallback
}

// TestVastbaseStorageRoundTrip exercises the full storage surface against a
// live Vastbase instance: DDL, writes, searches, and cleanup.
func TestVastbaseStorageRoundTrip(t *testing.T) {
	host := vbITEnvOr("RAGFLOW_TEST_VASTBASE_HOST", "")
	if host == "" {
		t.Skip("RAGFLOW_TEST_VASTBASE_HOST is not set")
	}
	port, err := strconv.Atoi(vbITEnvOr("RAGFLOW_TEST_VASTBASE_PORT", "5432"))
	if err != nil {
		t.Fatal(err)
	}
	compatibility := vbITEnvOr("RAGFLOW_TEST_VASTBASE_DBCOMPATIBILITY", "B")
	engine, err := NewEngine(config.VastbaseConfig{
		Host: host, Port: port,
		User:            vbITEnvOr("RAGFLOW_TEST_VASTBASE_USER", "ragflow"),
		Password:        vbITEnvOr("RAGFLOW_TEST_VASTBASE_PASSWORD", ""),
		DBName:          vbITEnvOr("RAGFLOW_TEST_VASTBASE_DBNAME", "ragflow"),
		DBCompatibility: compatibility,
		SSLMode:         vbITEnvOr("RAGFLOW_TEST_VASTBASE_SSL_MODE", "disable"),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	testStorageRoundTrip(t, engine)
}

func TestOpenGaussStorageRoundTrip(t *testing.T) {
	host := os.Getenv("RAGFLOW_TEST_OPENGAUSS_HOST")
	if host == "" {
		t.Skip("RAGFLOW_TEST_OPENGAUSS_HOST is not set")
	}
	port, err := strconv.Atoi(vbITEnvOr("RAGFLOW_TEST_OPENGAUSS_PORT", "5432"))
	if err != nil {
		t.Fatal(err)
	}
	engine, err := NewOpenGaussEngine(config.OpenGaussConfig{
		Host: host, Port: port, User: os.Getenv("RAGFLOW_TEST_OPENGAUSS_USER"),
		Password: os.Getenv("RAGFLOW_TEST_OPENGAUSS_PASSWORD"),
		Database: vbITEnvOr("RAGFLOW_TEST_OPENGAUSS_DATABASE", "postgres"),
		Schema:   vbITEnvOr("RAGFLOW_TEST_OPENGAUSS_SCHEMA", "public"),
		SSLMode:  vbITEnvOr("RAGFLOW_TEST_OPENGAUSS_SSL_MODE", "disable"),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	testStorageRoundTrip(t, engine)
	t.Run("dataset isolation and paging", func(t *testing.T) {
		ctx := t.Context()
		table := "og_scope_" + strconv.FormatInt(time.Now().UnixNano(), 10)
		defer engine.DropChunkStore(ctx, table, "")
		rows, err := engine.RunSQL(ctx, "SELECT current_schema() AS schema", "")
		if err != nil || len(rows) != 1 || rows[0]["schema"] != vbITEnvOr("RAGFLOW_TEST_OPENGAUSS_SCHEMA", "public") {
			t.Fatalf("schema: %v %v", rows, err)
		}
		for _, kb := range []string{"a", "b"} {
			rows := []map[string]interface{}{
				{"id": "same", "doc_id": "doc", "content_ltks": "common token", "q_2_vec": []float64{1, 0}, "source_id": []string{"source"}},
				{"id": "second", "doc_id": "doc", "content_ltks": "common token", "q_2_vec": []float64{0, 1}},
			}
			if _, err := engine.InsertChunks(ctx, rows, table, kb, ""); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := engine.InsertChunks(ctx, []map[string]interface{}{{"id": "same", "doc_id": "doc", "content_ltks": "changed", "q_3_vec": []float64{1, 0, 0}}}, table, "a", ""); err != nil {
			t.Fatal(err)
		}
		old, err := engine.GetChunk(ctx, table, "same", []string{"b"})
		if err != nil || old == nil || old.(map[string]interface{})["content_ltks"] != "common token" {
			t.Fatalf("sibling chunk: %v %v", old, err)
		}
		req := &types.SearchRequest{IndexNames: []string{table}, KbIDs: []string{"b"}, SelectFields: []string{"id"}, Limit: 1, Offset: 2, MatchExprs: []interface{}{&types.MatchTextExpr{MatchingText: "common"}}}
		page, err := engine.Search(ctx, req)
		if err != nil || page.Total != 2 || len(page.Chunks) != 0 {
			t.Fatalf("BM25 empty page: %v %v", page, err)
		}
		req.Limit = 1
		req.Offset = 1
		dense := &types.MatchDenseExpr{VectorColumnName: "q_2_vec", EmbeddingData: []float64{1, 0}, TopN: 10}
		for _, matches := range [][]interface{}{{dense}, {&types.MatchTextExpr{MatchingText: "common", TopN: 10}, dense, &types.FusionExpr{Method: "weighted_sum", TopN: 10}}} {
			req.MatchExprs = matches
			page, err := engine.Search(ctx, req)
			if err != nil || page.Total != 2 || len(page.Chunks) != 1 {
				t.Fatalf("ranked page: %v %v", page, err)
			}
		}
		req.Offset = 0
		req.Limit = 10
		req.KbIDs = []string{"a"}
		req.MatchExprs = []interface{}{&types.MatchDenseExpr{VectorColumnName: "q_2_vec", EmbeddingData: []float64{1, 0}, TopN: 10}}
		hits, err := engine.Search(ctx, req)
		if err != nil || len(hits.Chunks) != 1 || hits.Chunks[0]["id"] != "second" {
			t.Fatalf("stale vector: %v %v", hits, err)
		}
		edit := map[string]interface{}{"remove": map[string]interface{}{"source_id": "source"}, "add": map[string]interface{}{"source_id": "new"}}
		for i := 0; i < 2; i++ {
			if err := engine.UpdateChunks(ctx, map[string]interface{}{"id": "same"}, edit, table, "b"); err != nil {
				t.Fatal(err)
			}
		}
		row, err := engine.GetChunk(ctx, table, "same", []string{"b"})
		if err != nil || !reflect.DeepEqual(row.(map[string]interface{})["source_id"], []string{"new"}) {
			t.Fatalf("keyword edit: %v %v", row, err)
		}
		for _, field := range []string{"doc_id", "doc_ids", "id"} {
			n, err := engine.DeleteChunks(ctx, map[string]interface{}{field: []string{}}, table, "b")
			if err != nil || n != 0 {
				t.Fatalf("empty %s delete: n=%d err=%v", field, n, err)
			}
		}
		n, err := engine.DeleteChunks(ctx, map[string]interface{}{"exists": "source_id"}, table, "b")
		if err != nil || n != 1 {
			t.Fatalf("source_id exists delete: n=%d err=%v", n, err)
		}
	})
	t.Run("text fields, replacement and candidate windows", func(t *testing.T) {
		ctx := t.Context()
		table := "og_candidates_" + strconv.FormatInt(time.Now().UnixNano(), 10)
		defer engine.DropChunkStore(ctx, table, "")
		insert := func(docs ...map[string]interface{}) {
			t.Helper()
			if _, err := engine.InsertChunks(ctx, docs, table, "kb", ""); err != nil {
				t.Fatal(err)
			}
		}
		req := &types.SearchRequest{IndexNames: []string{table}, KbIDs: []string{"kb"}, SelectFields: []string{"id", "source_chunk_ids", "tag_feas"}, Limit: 10}
		search := func(total int64, ids ...string) {
			t.Helper()
			res, err := engine.Search(ctx, req)
			if err != nil {
				t.Fatal(err)
			}
			got := engine.GetChunkIDs(res.Chunks)
			if res.Total != total || !slices.Equal(got, ids) {
				t.Fatalf("total %d, IDs %v; want %d, %v", res.Total, got, total, ids)
			}
		}
		title := map[string]interface{}{"id": "title", "title_tks": "quartz", "content_ltks": "other", "source_chunk_ids": []string{"src", "longsrc"}, "source_doc_ids": []string{"doc"}, "tag_feas": map[string]float64{"red": .5}}
		body := map[string]interface{}{"id": "body", "content_ltks": "quartz"}
		insert(title, body)
		req.Filter = map[string]interface{}{"source_chunk_ids": "src"}
		search(1, "title")
		row, err := engine.GetChunk(ctx, table, "title", []string{"kb"})
		if err != nil {
			t.Fatal(err)
		}
		stored := row.(map[string]interface{})
		if !reflect.DeepEqual(stored["source_chunk_ids"], []string{"src", "longsrc"}) || !reflect.DeepEqual(stored["tag_feas"], map[string]interface{}{"red": .5}) {
			t.Fatalf("typed fields: %v", stored)
		}
		req.Filter = nil
		text := &types.MatchTextExpr{Fields: []string{"title_tks^10", "content_ltks"}, MatchingText: "quartz", TopN: 1}
		dense := &types.MatchDenseExpr{VectorColumnName: "q_2_vec", EmbeddingData: []float64{1, 0}, TopN: 10}
		fusion := &types.FusionExpr{Method: "weighted_sum", TopN: 1}
		// Simulate a table created with only the original content index.
		if _, err := engine.db.ExecContext(ctx, "DROP INDEX "+quoteIdent(regularIndexName(table, "title_tks_bm25"))); err != nil {
			t.Fatal(err)
		}
		req.MatchExprs = []interface{}{dense}
		search(0)
		req.MatchExprs = []interface{}{text, dense, fusion}
		search(1, "title")
		req.MatchExprs = []interface{}{text}
		search(1, "title")
		req.Offset = 1
		search(1)
		req.Offset = 0
		body["q_2_vec"] = []float64{1, 0}
		body["pagerank_fea"] = 2
		insert(body)
		req.MatchExprs = []interface{}{text, dense, fusion}
		req.Limit = 1
		search(1, "body")
		req.Offset = 1
		search(1)
		delete(title, "source_chunk_ids")
		delete(title, "tag_feas")
		insert(title)
		req.MatchExprs, req.Offset = nil, 0
		req.Filter = map[string]interface{}{"source_chunk_ids": "src"}
		search(0)
		req.Limit = 10
		req.OrderBy = (&types.OrderByExpr{}).Asc("id")
		req.Filter = map[string]any{"and": []any{}}
		search(2, "body", "title")
		req.Filter = map[string]any{"doc_id": []string{}}
		search(0)
		req.Filter = nil

		// Production recall uses a small positive lexical weight and a full dense weight.
		// Both strong lexical matches must reach the caller's term/vector reranker.
		delete(body, "pagerank_fea")
		body["q_2_vec"] = []float64{0.1, 0.995}
		insert(body)
		insert(map[string]any{"id": "neighbor", "q_2_vec": []float64{1, 0}, "content_ltks": "unrelated"})
		dense.ExtraOptions = map[string]any{"similarity": 0.2}
		text.TopN, fusion.TopN, req.Limit = 10, 10, 10
		fusion.FusionParams = map[string]any{"weights": "0.001,1"}
		req.MatchExprs = []any{text, dense, fusion}
		res, err := engine.Search(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		ids := engine.GetChunkIDs(res.Chunks)
		slices.Sort(ids)
		if !slices.Equal(ids, []string{"body", "neighbor", "title"}) {
			t.Fatalf("hybrid candidates = %v", ids)
		}

		req.MatchExprs = []any{dense}
		dense.ExtraOptions = nil
		dense.TopN, req.Offset, req.Limit = 0, 1, 1
		search(2, "body")
		dense.TopN = 1
		search(1)

		// Both legs agree on the first hit. The second page must still reach the next hit.
		insert(map[string]any{"id": "first", "doc_id": "paging", "q_2_vec": []float64{1, 0}, "title_tks": "quartz"})
		insert(map[string]any{"id": "next", "doc_id": "paging", "q_2_vec": []float64{0.5, 0.866}, "content_ltks": "quartz"})
		req.MatchExprs, req.Filter = []any{text, dense, fusion}, map[string]any{"doc_id": "paging"}
		text.TopN, dense.TopN, fusion.TopN = 0, 0, 0
		search(2, "next")
		text.TopN, dense.TopN = 1, 1
		search(1)
	})
	t.Run("keyword boundaries", func(t *testing.T) {
		ctx := t.Context()
		table := "og_keywords_" + strconv.FormatInt(time.Now().UnixNano(), 10)
		defer engine.DropChunkStore(ctx, table, "")
		values := map[string][]string{
			"left": {"C#", "Go"}, "right": {"C", "#Go"}, "plain": {"C", "Go"},
			"long":    {strings.Repeat("#", 254)},
			"escaped": {`###`, `x,"\y}`, "百分%_号"},
		}
		for id, words := range values {
			if _, err := engine.InsertChunks(ctx, []map[string]any{{"id": id, "tag_kwd": words}}, table, "kb", ""); err != nil {
				t.Fatal(err)
			}
		}
		check := func(id string, want []string) {
			t.Helper()
			row, err := engine.GetChunk(ctx, table, id, []string{"kb"})
			if err != nil || row == nil {
				t.Fatalf("get %s: %v", id, err)
			}
			if got := row.(map[string]any)["tag_kwd"]; !reflect.DeepEqual(got, want) {
				t.Fatalf("%s got %#v, want %#v", id, got, want)
			}
		}
		for id, words := range values {
			check(id, words)
		}
		for term, id := range map[string]string{"C#": "left", "#Go": "right", "###": "escaped", "百分%_号": "escaped"} {
			res, err := engine.Search(ctx, &types.SearchRequest{IndexNames: []string{table}, KbIDs: []string{"kb"}, Filter: map[string]any{"tag_kwd": term}})
			if err != nil || !slices.Equal(engine.GetChunkIDs(res.Chunks), []string{id}) {
				t.Fatalf("filter %q: %v, %v", term, res, err)
			}
		}
		update := func(id string, v map[string]any) {
			t.Helper()
			if err := engine.UpdateChunks(ctx, map[string]any{"id": id}, v, table, "kb"); err != nil {
				t.Fatal(err)
			}
		}
		for _, id := range []string{"plain", "left"} {
			update(id, map[string]any{"tag_kwd": []string{"C", "Go"}})
			edit := map[string]any{"remove": map[string]any{"tag_kwd": "C"}, "add": map[string]any{"tag_kwd": "C#"}}
			update(id, edit)
			update(id, edit)
			check(id, []string{"Go", "C#"})
			update(id, map[string]any{"remove": map[string]any{"tag_kwd": "C#"}})
			check(id, []string{"Go"})
		}
		long := strings.Repeat("k", 254)
		update("left", map[string]any{"tag_kwd": []string{long}})
		update("left", map[string]any{"add": map[string]any{"tag_kwd": long}})
		check("left", []string{long})
		update("left", map[string]any{"tag_kwd": "C###Go"})
		check("left", []string{"C###Go"})
		update("left", map[string]any{"remove": map[string]any{"tag_kwd": "C###Go"}})
		res, err := engine.Search(ctx, &types.SearchRequest{IndexNames: []string{table}, KbIDs: []string{"kb"}, Filter: map[string]any{"id": "left", "exists": "tag_kwd"}})
		if err != nil || len(res.Chunks) != 0 {
			t.Fatalf("exists after removing the last keyword: %v, %v", res, err)
		}
	})
}

func testStorageRoundTrip(t *testing.T, engine *Engine) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	if err := engine.Ping(ctx); err != nil {
		t.Fatalf("ping %s: %v", engine.GetType(), err)
	}

	suffix := strconv.FormatInt(time.Now().UnixNano(), 10)
	table := "vb_it_" + suffix
	dataset := "kb-" + suffix
	defer engine.DropChunkStore(ctx, table, "")

	// --- Chunk store: DDL, dynamic columns, storage-format round trip ---
	if err := engine.CreateChunkStore(ctx, table, dataset, 3, "naive", ""); err != nil {
		t.Fatal(err)
	}
	exists, err := engine.ChunkStoreExists(ctx, table, dataset)
	if err != nil || !exists {
		t.Fatalf("chunk store exists = %v err = %v", exists, err)
	}
	if _, err := engine.InsertChunks(ctx, []map[string]interface{}{
		{
			"id": "c1", "kb_id": dataset, "doc_id": "doc-1",
			"content_with_weight": "hello vastbase world", "content_ltks": "hello vastbase world",
			"important_kwd": []interface{}{"hello", "vastbase"},
			"metadata":      map[string]interface{}{"_group_id": "g1"},
			"position_int":  []interface{}{[]interface{}{int64(1), 2, 3, 4, 5}},
			"page_num_int":  []interface{}{int64(1)},
			"custom_field":  "dynamic column value",
			"q_3_vec":       []interface{}{0.1, 0.2, 0.3},
		},
		{
			"id": "c2", "kb_id": dataset, "doc_id": "doc-1",
			"content_with_weight": "second chunk", "content_ltks": "second chunk",
			"available_int": 1, "q_3_vec": []interface{}{0.9, 0.8, 0.7},
		},
	}, table, dataset, ""); err != nil {
		t.Fatal(err)
	}
	row, err := engine.GetChunk(ctx, table, "c1", []string{dataset})
	if err != nil {
		t.Fatal(err)
	}
	chunk := row.(map[string]interface{})
	if !reflect.DeepEqual(chunk["important_kwd"], []string{"hello", "vastbase"}) {
		t.Fatalf("keyword round trip = %#v", chunk["important_kwd"])
	}
	positions, ok := chunk["position_int"].([][]int64)
	if !ok || len(positions) != 1 || len(positions[0]) != 5 || positions[0][0] != 1 {
		t.Fatalf("position_int regroup = %#v", chunk["position_int"])
	}
	if vector, ok := chunk["q_3_vec"].([]float64); !ok || len(vector) != 3 {
		t.Fatalf("vector round trip = %#v", chunk["q_3_vec"])
	}
	if chunk["custom_field"] != "dynamic column value" {
		t.Fatalf("dynamic column round trip = %#v", chunk["custom_field"])
	}
	if groupID, _ := chunk["metadata"].(map[string]interface{}); groupID["_group_id"] != "g1" {
		t.Fatalf("metadata JSON round trip = %#v", chunk["metadata"])
	}

	// --- Four retrieval paths ---
	textResult, err := engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{table}, KbIDs: []string{dataset}, Limit: 10,
		SelectFields: []string{"id", "content_ltks"},
		MatchExprs: []interface{}{&types.MatchTextExpr{
			Fields: []string{"content_ltks"}, MatchingText: "vastbase", TopN: 10,
		}},
	})
	if err != nil {
		t.Fatalf("fulltext search: %v", err)
	}
	if len(textResult.Chunks) != 1 || textResult.Chunks[0]["id"] != "c1" {
		t.Fatalf("fulltext hits = %#v", textResult.Chunks)
	}

	vectorResult, err := engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{table}, KbIDs: []string{dataset}, Limit: 10,
		SelectFields: []string{"id"},
		MatchExprs: []interface{}{&types.MatchDenseExpr{
			VectorColumnName: "q_3_vec", EmbeddingData: []float64{0.1, 0.2, 0.3},
			EmbeddingDataType: "float", TopN: 10,
		}},
	})
	if err != nil {
		t.Fatalf("vector search: %v", err)
	}
	if len(vectorResult.Chunks) != 2 || vectorResult.Chunks[0]["id"] != "c1" {
		t.Fatalf("knn order = %#v", vectorResult.Chunks)
	}

	fusionResult, err := engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{table}, KbIDs: []string{dataset}, Limit: 10,
		SelectFields: []string{"id"},
		MatchExprs: []interface{}{
			&types.MatchTextExpr{Fields: []string{"content_ltks"}, MatchingText: "vastbase", TopN: 10},
			&types.MatchDenseExpr{VectorColumnName: "q_3_vec", EmbeddingData: []float64{0.1, 0.2, 0.3},
				EmbeddingDataType: "float", TopN: 10},
			&types.FusionExpr{Method: "weighted_sum", TopN: 10,
				FusionParams: map[string]interface{}{"weights": "0.5,0.5"}},
		},
	})
	if err != nil {
		t.Fatalf("fusion search: %v", err)
	}
	if len(fusionResult.Chunks) != 2 || fusionResult.Chunks[0]["id"] != "c1" {
		t.Fatalf("fusion order = %#v", fusionResult.Chunks)
	}

	filterResult, err := engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{table}, KbIDs: []string{dataset}, Limit: 10,
		SelectFields: []string{"id"}, Filter: map[string]interface{}{"doc_id": "doc-1"},
	})
	if err != nil {
		t.Fatalf("filter search: %v", err)
	}
	if filterResult.Total != 2 || len(filterResult.Chunks) != 2 {
		t.Fatalf("filter total = %d chunks = %#v", filterResult.Total, filterResult.Chunks)
	}

	// --- Update + pagerank + delete ---
	if err := engine.UpdateChunks(ctx, map[string]interface{}{"id": "c2"},
		map[string]interface{}{"important_kwd": []interface{}{"tagged"}}, table, dataset); err != nil {
		t.Fatal(err)
	}
	if err := engine.AdjustChunkPagerank(ctx, table, "c1", dataset, 1.5, 0, 10); err != nil {
		t.Fatal(err)
	}
	row, err = engine.GetChunk(ctx, table, "c1", []string{dataset})
	if err != nil {
		t.Fatal(err)
	}
	if pagerank, _ := numberToFloat(row.(map[string]interface{})["pagerank_fea"]); pagerank != 1.5 {
		t.Fatalf("pagerank after adjust = %#v", row.(map[string]interface{})["pagerank_fea"])
	}
	deleted, err := engine.DeleteChunks(ctx, map[string]interface{}{"id": "c2"}, table, dataset)
	if err != nil || deleted != 1 {
		t.Fatalf("delete = %d err = %v", deleted, err)
	}

	// --- Memory store: tsquery fulltext + fusion ---
	memoryTable := "memory_vb_it_" + suffix
	memoryID := "mem-" + suffix
	defer engine.DropChunkStore(ctx, memoryTable, "")
	if err := engine.CreateChunkStore(ctx, memoryTable, memoryID, 0, "", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := engine.InsertChunks(ctx, []map[string]interface{}{
		{"id": memoryID + "_1", "content": "remember the vastbase meeting", "status": true,
			"content_embed": []interface{}{0.25, 0.5}},
	}, memoryTable, memoryID, ""); err != nil {
		t.Fatal(err)
	}
	memoryText, err := engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{memoryTable}, KbIDs: []string{memoryID}, Limit: 10,
		SelectFields: []string{"content", "status"},
		MatchExprs:   []interface{}{&types.MatchTextExpr{MatchingText: "vastbase meeting"}},
	})
	if err != nil {
		t.Fatalf("memory fulltext: %v", err)
	}
	if len(memoryText.Chunks) != 1 || memoryText.Chunks[0]["content"] != "remember the vastbase meeting" {
		t.Fatalf("memory fulltext hits = %#v", memoryText.Chunks)
	}
	memoryFusion, err := engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{memoryTable}, KbIDs: []string{memoryID}, Limit: 10,
		SelectFields: []string{"content"},
		MatchExprs: []interface{}{
			&types.MatchTextExpr{MatchingText: "vastbase", TopN: 10},
			&types.MatchDenseExpr{VectorColumnName: "q_2_vec", EmbeddingData: []float64{0.25, 0.5},
				EmbeddingDataType: "float", TopN: 10},
			&types.FusionExpr{Method: "weighted_sum", TopN: 10,
				FusionParams: map[string]interface{}{"weights": "0.5,0.5"}},
		},
	})
	if err != nil {
		t.Fatalf("memory fusion: %v", err)
	}
	if len(memoryFusion.Chunks) != 1 {
		t.Fatalf("memory fusion hits = %#v", memoryFusion.Chunks)
	}

	// --- Metadata store CRUD ---
	tenant := "it" + suffix
	defer engine.DropMetadataStore(ctx, tenant)
	if err := engine.CreateMetadataStore(ctx, tenant); err != nil {
		t.Fatal(err)
	}
	if _, err := engine.InsertMetadata(ctx, []map[string]interface{}{
		{"id": "md-1", "kb_id": dataset, "doc_id": "doc-1",
			"meta_fields": map[string]interface{}{"year": 2026, "author": "it"}},
	}, tenant); err != nil {
		t.Fatal(err)
	}
	metaResult, err := engine.SearchMetadata(ctx, &types.SearchMetadataRequest{
		TenantID: tenant, Limit: 10, Filter: map[string]interface{}{"kb_id": dataset},
	})
	if err != nil {
		t.Fatalf("metadata search: %v", err)
	}
	if metaResult.Total != 1 || len(metaResult.MetadataRecords) != 1 {
		t.Fatalf("metadata search result = %#v", metaResult)
	}
	if err := engine.UpdateMetadata(ctx, "md-1", dataset,
		map[string]interface{}{"year": 2026, "author": "updated"}, tenant); err != nil {
		t.Fatal(err)
	}
	metaResult, err = engine.SearchMetadata(ctx, &types.SearchMetadataRequest{
		TenantID: tenant, Limit: 10, Filter: map[string]interface{}{"doc_id": "doc-1"},
	})
	if err != nil {
		t.Fatal(err)
	}
	fields, _ := metaResult.MetadataRecords[0]["meta_fields"].(map[string]interface{})
	if fields["author"] != "updated" {
		t.Fatalf("metadata update = %#v", metaResult.MetadataRecords[0])
	}
	if _, err := engine.DeleteMetadata(ctx, map[string]interface{}{"id": "md-1"}, tenant); err != nil {
		t.Fatal(err)
	}

	// --- Drop deletes dataset rows but keeps the shared table ---
	remaining, err := engine.InsertChunks(ctx, []map[string]interface{}{
		{"id": "c3", "kb_id": dataset, "content_ltks": "third"},
	}, table, dataset, "")
	if err != nil {
		t.Fatal(err)
	}
	_ = remaining
	if err := engine.DropChunkStore(ctx, table, dataset); err != nil {
		t.Fatal(err)
	}
	filterResult, err = engine.Search(ctx, &types.SearchRequest{
		IndexNames: []string{table}, KbIDs: []string{dataset}, Limit: 10,
		SelectFields: []string{"id"},
		MatchExprs:   []interface{}{&types.MatchTextExpr{Fields: []string{"content_ltks"}, MatchingText: "third"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(filterResult.Chunks) != 0 {
		t.Fatalf("rows survived dataset drop: %#v", filterResult.Chunks)
	}
}
