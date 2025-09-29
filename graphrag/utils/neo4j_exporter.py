# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

import pandas as pd
from neo4j import GraphDatabase
import json
from pathlib import Path


class Neo4jExporter:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def export_query_used_data(self, config, query_data_path):
        """导出查询使用的数据到Neo4j"""
        # 加载查询使用的数据
        with open(query_data_path, "r") as f:
            query_data = json.load(f)

        # 加载相关的parquet文件
        entities = pd.read_parquet(Path(config.output.base_dir) / "entities.parquet")
        relationships = pd.read_parquet(Path(config.output.base_dir) / "relationships.parquet")
        communities = pd.read_parquet(Path(config.output.base_dir) / "communities.parquet")

        # 筛选出查询使用的实体
        used_entities = entities[entities["id"].isin(query_data["used_entity_ids"])]
        # 筛选出相关的关系
        used_relationships = relationships[
            relationships["source_id"].isin(query_data["used_entity_ids"]) |
            relationships["target_id"].isin(query_data["used_entity_ids"])
            ]

        # 执行导入
        with self.driver.session() as session:
            # 先清除之前的查询结果标记
            session.run("MATCH (n:QueryNode) DETACH DELETE n")
            session.run("MATCH ()-[r:QueryRelationship]-() DELETE r")

            # 导入实体
            for _, row in used_entities.iterrows():
                session.run("""
                    MERGE (e:Entity {id: $id})
                    SET e.name = $name, e.type = $type
                    MERGE (q:QueryNode {query: $query})
                    MERGE (q)-[:USED]->(e)
                """, id=row["id"], name=row["name"], type=row["type"], query=query_data["query"])

            # 导入关系
            for _, row in used_relationships.iterrows():
                session.run("""
                    MERGE (s:Entity {id: $source_id})
                    MERGE (t:Entity {id: $target_id})
                    MERGE (s)-[r:RELATIONSHIP {type: $type, weight: $weight}]->(t)
                    MERGE (q:QueryNode {query: $query})
                    MERGE (q)-[:USED]->(r)
                """, source_id=row["source_id"], target_id=row["target_id"],
                            type=row["type"], weight=row["weight"], query=query_data["query"])

        print(f"成功导出 {len(used_entities)} 个实体和 {len(used_relationships)} 个关系到Neo4j")