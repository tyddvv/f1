//! Phase 1: SQL Lexer & Parser (`src/backend/parser/scan.l`, `gram.y`, `parser.c`).
//!
//! Translates raw SQL text into an unbound Abstract Syntax Tree ([`RawStmt`])
//! without touching the system catalog.

pub mod ast;
pub mod lexer;

pub use ast::{
    BinaryOp, OrderByItem, RawAggFunc, RawExpr, RawJoinType, RawLiteral, RawStmt, SelectItem,
    SelectStmt, TableRef, UnaryOp,
};
pub use lexer::{tokenize, ParseError, Token, TokenKind};

/// Parses a single SQL statement (`SELECT` or `EXPLAIN SELECT`) into a [`RawStmt`],
/// mirroring PostgreSQL's `raw_parser`.
pub fn parse_sql(sql: &str) -> Result<RawStmt, ParseError> {
    let tokens = tokenize(sql)?;
    let mut parser = Parser { tokens, idx: 0 };
    let stmt = parser.parse_stmt()?;
    if parser.peek_kind() == &TokenKind::Semicolon {
        parser.advance();
    }
    if parser.peek_kind() != &TokenKind::Eof {
        return Err(parser.err(format!(
            "unexpected trailing token {:?}",
            parser.peek_kind()
        )));
    }
    Ok(stmt)
}

struct Parser {
    tokens: Vec<Token>,
    idx: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.tokens[self.idx]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.tokens[self.idx].kind
    }

    fn peek_next_kind(&self) -> &TokenKind {
        self.tokens
            .get(self.idx + 1)
            .map_or(&TokenKind::Eof, |t| &t.kind)
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.idx];
        if self.idx + 1 < self.tokens.len() {
            self.idx += 1;
        }
        tok
    }

    fn err(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            pos: self.peek().pos,
            message: message.into(),
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<(), ParseError> {
        if self.peek_kind() == expected {
            self.advance();
            Ok(())
        } else {
            Err(self.err(format!(
                "expected {expected:?}, found {:?}",
                self.peek_kind()
            )))
        }
    }

    fn parse_stmt(&mut self) -> Result<RawStmt, ParseError> {
        if self.peek_kind() == &TokenKind::Explain {
            self.advance();
            let mut costs = true;
            if self.peek_kind() == &TokenKind::LParen {
                self.advance();
                while self.peek_kind() != &TokenKind::RParen {
                    if self.peek_kind() == &TokenKind::Costs {
                        self.advance();
                        if self.peek_kind() == &TokenKind::Off
                            || self.peek_kind() == &TokenKind::False
                        {
                            costs = false;
                            self.advance();
                        } else if self.peek_kind() == &TokenKind::True {
                            costs = true;
                            self.advance();
                        }
                    } else {
                        return Err(self.err("unsupported EXPLAIN option"));
                    }
                    if self.peek_kind() == &TokenKind::Comma {
                        self.advance();
                    }
                }
                self.expect(&TokenKind::RParen)?;
            }
            let stmt = self.parse_select()?;
            Ok(RawStmt::Explain {
                costs,
                stmt: Box::new(stmt),
            })
        } else {
            Ok(RawStmt::Select(self.parse_select()?))
        }
    }

    fn parse_select(&mut self) -> Result<SelectStmt, ParseError> {
        self.expect(&TokenKind::Select)?;

        let distinct = if self.peek_kind() == &TokenKind::Distinct {
            self.advance();
            true
        } else {
            false
        };

        let target_list = self.parse_select_list()?;

        let from_clause = if self.peek_kind() == &TokenKind::From {
            self.advance();
            self.parse_from_clause()?
        } else {
            Vec::new()
        };

        let where_clause = if self.peek_kind() == &TokenKind::Where {
            self.advance();
            Some(self.parse_expr()?)
        } else {
            None
        };

        let group_by = if self.peek_kind() == &TokenKind::Group {
            self.advance();
            self.expect(&TokenKind::By)?;
            self.parse_expr_list()?
        } else {
            Vec::new()
        };

        let having = if self.peek_kind() == &TokenKind::Having {
            self.advance();
            Some(self.parse_expr()?)
        } else {
            None
        };

        let order_by = if self.peek_kind() == &TokenKind::Order {
            self.advance();
            self.expect(&TokenKind::By)?;
            self.parse_order_by_list()?
        } else {
            Vec::new()
        };

        let mut limit = None;
        let mut offset = None;
        loop {
            match self.peek_kind() {
                TokenKind::Limit if limit.is_none() => {
                    self.advance();
                    limit = Some(self.parse_u64_literal()?);
                }
                TokenKind::Offset if offset.is_none() => {
                    self.advance();
                    offset = Some(self.parse_u64_literal()?);
                }
                _ => break,
            }
        }

        Ok(SelectStmt {
            distinct,
            target_list,
            from_clause,
            where_clause,
            group_by,
            having,
            order_by,
            limit,
            offset,
        })
    }

    fn parse_u64_literal(&mut self) -> Result<u64, ParseError> {
        match self.peek_kind() {
            TokenKind::IntLit(v) if *v >= 0 => {
                let n = (*v).cast_unsigned();
                self.advance();
                Ok(n)
            }
            _ => Err(self.err("expected non-negative integer literal")),
        }
    }

    fn parse_select_list(&mut self) -> Result<Vec<SelectItem>, ParseError> {
        let mut items = Vec::new();
        loop {
            let item = if self.peek_kind() == &TokenKind::Star {
                self.advance();
                SelectItem::Wildcard
            } else if let TokenKind::Ident(table) = self.peek_kind().clone() {
                if self.peek_next_kind() == &TokenKind::Dot
                    && self
                        .tokens
                        .get(self.idx + 2)
                        .is_some_and(|t| t.kind == TokenKind::Star)
                {
                    self.advance(); // ident
                    self.advance(); // .
                    self.advance(); // *
                    SelectItem::QualifiedWildcard(table)
                } else {
                    self.parse_select_expr_item()?
                }
            } else {
                self.parse_select_expr_item()?
            };
            items.push(item);
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        Ok(items)
    }

    fn parse_select_expr_item(&mut self) -> Result<SelectItem, ParseError> {
        let expr = self.parse_expr()?;
        let alias = self.parse_optional_alias()?;
        Ok(SelectItem::Expr { expr, alias })
    }

    fn parse_optional_alias(&mut self) -> Result<Option<String>, ParseError> {
        if self.peek_kind() == &TokenKind::As {
            self.advance();
            return Ok(Some(self.expect_ident()?));
        }
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            self.advance();
            return Ok(Some(name));
        }
        Ok(None)
    }

    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Ident(s) => {
                self.advance();
                Ok(s)
            }
            other => Err(self.err(format!("expected identifier, found {other:?}"))),
        }
    }

    fn parse_from_clause(&mut self) -> Result<Vec<TableRef>, ParseError> {
        let mut refs = Vec::new();
        loop {
            refs.push(self.parse_table_ref()?);
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        Ok(refs)
    }

    fn parse_table_ref(&mut self) -> Result<TableRef, ParseError> {
        let mut left = self.parse_table_factor()?;
        while let Some(join_type) = self.try_parse_join_type()? {
            let right = self.parse_table_factor()?;
            let on = if join_type == RawJoinType::Cross {
                None
            } else {
                self.expect(&TokenKind::On)?;
                Some(self.parse_expr()?)
            };
            left = TableRef::Join {
                left: Box::new(left),
                right: Box::new(right),
                join_type,
                on,
            };
        }
        Ok(left)
    }

    fn parse_table_factor(&mut self) -> Result<TableRef, ParseError> {
        if self.peek_kind() == &TokenKind::LParen {
            self.advance();
            let inner = self.parse_table_ref()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(inner);
        }
        let name = self.expect_ident()?;
        let alias = self.parse_optional_alias()?;
        Ok(TableRef::Relation { name, alias })
    }

    fn try_parse_join_type(&mut self) -> Result<Option<RawJoinType>, ParseError> {
        match self.peek_kind() {
            TokenKind::Join => {
                self.advance();
                Ok(Some(RawJoinType::Inner))
            }
            TokenKind::Inner => {
                self.advance();
                self.expect(&TokenKind::Join)?;
                Ok(Some(RawJoinType::Inner))
            }
            TokenKind::Left => {
                self.advance();
                if self.peek_kind() == &TokenKind::Outer {
                    self.advance();
                }
                self.expect(&TokenKind::Join)?;
                Ok(Some(RawJoinType::Left))
            }
            TokenKind::Right => {
                self.advance();
                if self.peek_kind() == &TokenKind::Outer {
                    self.advance();
                }
                self.expect(&TokenKind::Join)?;
                Ok(Some(RawJoinType::Right))
            }
            TokenKind::Full => {
                self.advance();
                if self.peek_kind() == &TokenKind::Outer {
                    self.advance();
                }
                self.expect(&TokenKind::Join)?;
                Ok(Some(RawJoinType::Full))
            }
            TokenKind::Cross => {
                self.advance();
                self.expect(&TokenKind::Join)?;
                Ok(Some(RawJoinType::Cross))
            }
            _ => Ok(None),
        }
    }

    fn parse_order_by_list(&mut self) -> Result<Vec<OrderByItem>, ParseError> {
        let mut items = Vec::new();
        loop {
            let expr = self.parse_expr()?;
            let asc = match self.peek_kind() {
                TokenKind::Asc => {
                    self.advance();
                    true
                }
                TokenKind::Desc => {
                    self.advance();
                    false
                }
                _ => true,
            };
            let nulls_first = if self.peek_kind() == &TokenKind::Nulls {
                self.advance();
                match self.peek_kind() {
                    TokenKind::First => {
                        self.advance();
                        Some(true)
                    }
                    TokenKind::Last => {
                        self.advance();
                        Some(false)
                    }
                    _ => return Err(self.err("expected FIRST or LAST after NULLS")),
                }
            } else {
                None
            };
            items.push(OrderByItem {
                expr,
                asc,
                nulls_first,
            });
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        Ok(items)
    }

    fn parse_expr_list(&mut self) -> Result<Vec<RawExpr>, ParseError> {
        let mut list = Vec::new();
        loop {
            list.push(self.parse_expr()?);
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        Ok(list)
    }

    // Precedence climbing: OR -> AND -> NOT -> comparison/IS/IN/BETWEEN -> add/sub -> mul/div -> unary -> primary
    fn parse_expr(&mut self) -> Result<RawExpr, ParseError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<RawExpr, ParseError> {
        let mut left = self.parse_and()?;
        while self.peek_kind() == &TokenKind::Or {
            self.advance();
            let right = self.parse_and()?;
            left = RawExpr::BinaryOp {
                left: Box::new(left),
                op: BinaryOp::Or,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<RawExpr, ParseError> {
        let mut left = self.parse_not()?;
        while self.peek_kind() == &TokenKind::And {
            self.advance();
            let right = self.parse_not()?;
            left = RawExpr::BinaryOp {
                left: Box::new(left),
                op: BinaryOp::And,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<RawExpr, ParseError> {
        if self.peek_kind() == &TokenKind::Not {
            self.advance();
            let expr = self.parse_not()?;
            return Ok(RawExpr::UnaryOp {
                op: UnaryOp::Not,
                expr: Box::new(expr),
            });
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<RawExpr, ParseError> {
        let left = self.parse_additive()?;

        // IS [NOT] NULL
        if self.peek_kind() == &TokenKind::Is {
            self.advance();
            let negated = if self.peek_kind() == &TokenKind::Not {
                self.advance();
                true
            } else {
                false
            };
            self.expect(&TokenKind::Null)?;
            return Ok(RawExpr::IsNull {
                expr: Box::new(left),
                negated,
            });
        }

        // [NOT] IN (...) / [NOT] BETWEEN ... AND ...
        let negated = if self.peek_kind() == &TokenKind::Not
            && matches!(self.peek_next_kind(), TokenKind::In | TokenKind::Between)
        {
            self.advance();
            true
        } else {
            false
        };

        if self.peek_kind() == &TokenKind::In {
            self.advance();
            self.expect(&TokenKind::LParen)?;
            let list = self.parse_expr_list()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(RawExpr::InList {
                expr: Box::new(left),
                list,
                negated,
            });
        }

        if self.peek_kind() == &TokenKind::Between {
            self.advance();
            let low = self.parse_additive()?;
            self.expect(&TokenKind::And)?;
            let high = self.parse_additive()?;
            return Ok(RawExpr::Between {
                expr: Box::new(left),
                low: Box::new(low),
                high: Box::new(high),
                negated,
            });
        }

        let op = match self.peek_kind() {
            TokenKind::Eq => Some(BinaryOp::Eq),
            TokenKind::NotEq => Some(BinaryOp::NotEq),
            TokenKind::Lt => Some(BinaryOp::Lt),
            TokenKind::LtEq => Some(BinaryOp::LtEq),
            TokenKind::Gt => Some(BinaryOp::Gt),
            TokenKind::GtEq => Some(BinaryOp::GtEq),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            let right = self.parse_additive()?;
            return Ok(RawExpr::BinaryOp {
                left: Box::new(left),
                op,
                right: Box::new(right),
            });
        }
        Ok(left)
    }

    fn parse_additive(&mut self) -> Result<RawExpr, ParseError> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.advance();
            let right = self.parse_multiplicative()?;
            left = RawExpr::BinaryOp {
                left: Box::new(left),
                op,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<RawExpr, ParseError> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                _ => break,
            };
            self.advance();
            let right = self.parse_unary()?;
            left = RawExpr::BinaryOp {
                left: Box::new(left),
                op,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<RawExpr, ParseError> {
        if self.peek_kind() == &TokenKind::Minus {
            self.advance();
            let expr = self.parse_unary()?;
            return Ok(RawExpr::UnaryOp {
                op: UnaryOp::Neg,
                expr: Box::new(expr),
            });
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<RawExpr, ParseError> {
        match self.peek_kind().clone() {
            TokenKind::Null => {
                self.advance();
                Ok(RawExpr::Literal(RawLiteral::Null))
            }
            TokenKind::True => {
                self.advance();
                Ok(RawExpr::Literal(RawLiteral::Bool(true)))
            }
            TokenKind::False => {
                self.advance();
                Ok(RawExpr::Literal(RawLiteral::Bool(false)))
            }
            TokenKind::IntLit(v) => {
                self.advance();
                Ok(RawExpr::Literal(RawLiteral::Int(v)))
            }
            TokenKind::FloatLit(v) => {
                self.advance();
                Ok(RawExpr::Literal(RawLiteral::Float(v)))
            }
            TokenKind::StringLit(s) => {
                self.advance();
                Ok(RawExpr::Literal(RawLiteral::String(s)))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            TokenKind::Ident(ident) => {
                self.advance();
                // Aggregate function call?
                if self.peek_kind() == &TokenKind::LParen {
                    return self.parse_aggregate_call(&ident);
                }
                // Qualified column reference: table.col
                if self.peek_kind() == &TokenKind::Dot {
                    self.advance();
                    let column = self.expect_ident()?;
                    return Ok(RawExpr::ColumnRef {
                        table: Some(ident),
                        column,
                    });
                }
                Ok(RawExpr::ColumnRef {
                    table: None,
                    column: ident,
                })
            }
            other => Err(self.err(format!("unexpected token {other:?} in expression"))),
        }
    }

    fn parse_aggregate_call(&mut self, name: &str) -> Result<RawExpr, ParseError> {
        let func = match name.to_ascii_lowercase().as_str() {
            "count" => RawAggFunc::Count,
            "sum" => RawAggFunc::Sum,
            "avg" => RawAggFunc::Avg,
            "min" => RawAggFunc::Min,
            "max" => RawAggFunc::Max,
            _ => return Err(self.err(format!("unknown function '{name}'"))),
        };
        self.expect(&TokenKind::LParen)?;
        if self.peek_kind() == &TokenKind::Star {
            if func != RawAggFunc::Count {
                return Err(self.err(format!(
                    "'{name}(*)' is not valid; only COUNT(*) is allowed"
                )));
            }
            self.advance();
            self.expect(&TokenKind::RParen)?;
            return Ok(RawExpr::Aggregate {
                func,
                arg: None,
                distinct: false,
            });
        }
        let distinct = if self.peek_kind() == &TokenKind::Distinct {
            self.advance();
            true
        } else {
            false
        };
        let arg = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        Ok(RawExpr::Aggregate {
            func,
            arg: Some(Box::new(arg)),
            distinct,
        })
    }
}
