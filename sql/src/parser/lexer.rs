//! SQL Lexer mirroring PostgreSQL's `src/backend/parser/scan.l`.

use std::fmt;

/// A single lexical token with its byte offset in the source SQL string.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token kind.
    pub kind: TokenKind,
    /// Byte offset where the token starts.
    pub pos: usize,
}

/// SQL token kinds.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Keywords
    /// `SELECT`
    Select,
    /// `DISTINCT`
    Distinct,
    /// `FROM`
    From,
    /// `WHERE`
    Where,
    /// `AS`
    As,
    /// `JOIN`
    Join,
    /// `INNER`
    Inner,
    /// `LEFT`
    Left,
    /// `RIGHT`
    Right,
    /// `FULL`
    Full,
    /// `OUTER`
    Outer,
    /// `CROSS`
    Cross,
    /// `ON`
    On,
    /// `GROUP`
    Group,
    /// `BY`
    By,
    /// `HAVING`
    Having,
    /// `ORDER`
    Order,
    /// `ASC`
    Asc,
    /// `DESC`
    Desc,
    /// `NULLS`
    Nulls,
    /// `FIRST`
    First,
    /// `LAST`
    Last,
    /// `LIMIT`
    Limit,
    /// `OFFSET`
    Offset,
    /// `AND`
    And,
    /// `OR`
    Or,
    /// `NOT`
    Not,
    /// `IS`
    Is,
    /// `NULL`
    Null,
    /// `TRUE`
    True,
    /// `FALSE`
    False,
    /// `IN`
    In,
    /// `BETWEEN`
    Between,
    /// `EXPLAIN`
    Explain,
    /// `COSTS`
    Costs,
    /// `OFF`
    Off,

    // Identifiers and literals
    /// Unquoted or double-quoted identifier.
    Ident(String),
    /// Integer literal.
    IntLit(i64),
    /// Floating-point literal.
    FloatLit(f64),
    /// Single-quoted string literal.
    StringLit(String),

    // Punctuation & operators
    /// `,`
    Comma,
    /// `.`
    Dot,
    /// `;`
    Semicolon,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `*`
    Star,
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `/`
    Slash,
    /// `=`
    Eq,
    /// `!=` or `<>`
    NotEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,

    /// End of input.
    Eof,
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Error produced during lexing or parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// Byte offset in the input SQL string.
    pub pos: usize,
    /// Human-readable diagnostic message.
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "syntax error at position {}: {}", self.pos, self.message)
    }
}

impl std::error::Error for ParseError {}

/// Tokenizes a SQL string into a [`Vec<Token>`] ending with [`TokenKind::Eof`].
#[allow(clippy::too_many_lines)]
pub fn tokenize(input: &str) -> Result<Vec<Token>, ParseError> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut tokens = Vec::new();

    while pos < len {
        let b = bytes[pos];
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        // Line comment `-- ...`
        if b == b'-' && pos + 1 < len && bytes[pos + 1] == b'-' {
            pos += 2;
            while pos < len && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }

        let start = pos;
        match b {
            b',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    pos: start,
                });
                pos += 1;
            }
            b'.' => {
                tokens.push(Token {
                    kind: TokenKind::Dot,
                    pos: start,
                });
                pos += 1;
            }
            b';' => {
                tokens.push(Token {
                    kind: TokenKind::Semicolon,
                    pos: start,
                });
                pos += 1;
            }
            b'(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    pos: start,
                });
                pos += 1;
            }
            b')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    pos: start,
                });
                pos += 1;
            }
            b'*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    pos: start,
                });
                pos += 1;
            }
            b'+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    pos: start,
                });
                pos += 1;
            }
            b'-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    pos: start,
                });
                pos += 1;
            }
            b'/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    pos: start,
                });
                pos += 1;
            }
            b'=' => {
                tokens.push(Token {
                    kind: TokenKind::Eq,
                    pos: start,
                });
                pos += 1;
            }
            b'!' => {
                if pos + 1 < len && bytes[pos + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::NotEq,
                        pos: start,
                    });
                    pos += 2;
                } else {
                    return Err(ParseError {
                        pos: start,
                        message: "unexpected '!' (did you mean '!='?)".to_string(),
                    });
                }
            }
            b'<' => {
                if pos + 1 < len && bytes[pos + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::LtEq,
                        pos: start,
                    });
                    pos += 2;
                } else if pos + 1 < len && bytes[pos + 1] == b'>' {
                    tokens.push(Token {
                        kind: TokenKind::NotEq,
                        pos: start,
                    });
                    pos += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Lt,
                        pos: start,
                    });
                    pos += 1;
                }
            }
            b'>' => {
                if pos + 1 < len && bytes[pos + 1] == b'=' {
                    tokens.push(Token {
                        kind: TokenKind::GtEq,
                        pos: start,
                    });
                    pos += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Gt,
                        pos: start,
                    });
                    pos += 1;
                }
            }
            b'\'' => {
                pos += 1;
                let mut s = String::new();
                let mut closed = false;
                while pos < len {
                    if bytes[pos] == b'\'' {
                        if pos + 1 < len && bytes[pos + 1] == b'\'' {
                            s.push('\'');
                            pos += 2;
                        } else {
                            pos += 1;
                            closed = true;
                            break;
                        }
                    } else {
                        s.push(bytes[pos] as char);
                        pos += 1;
                    }
                }
                if !closed {
                    return Err(ParseError {
                        pos: start,
                        message: "unterminated string literal".to_string(),
                    });
                }
                tokens.push(Token {
                    kind: TokenKind::StringLit(s),
                    pos: start,
                });
            }
            b'"' => {
                pos += 1;
                let mut s = String::new();
                let mut closed = false;
                while pos < len {
                    if bytes[pos] == b'"' {
                        pos += 1;
                        closed = true;
                        break;
                    }
                    s.push(bytes[pos] as char);
                    pos += 1;
                }
                if !closed {
                    return Err(ParseError {
                        pos: start,
                        message: "unterminated quoted identifier".to_string(),
                    });
                }
                tokens.push(Token {
                    kind: TokenKind::Ident(s),
                    pos: start,
                });
            }
            b'0'..=b'9' => {
                let mut is_float = false;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos < len
                    && bytes[pos] == b'.'
                    && pos + 1 < len
                    && bytes[pos + 1].is_ascii_digit()
                {
                    is_float = true;
                    pos += 1;
                    while pos < len && bytes[pos].is_ascii_digit() {
                        pos += 1;
                    }
                }
                let slice = &input[start..pos];
                if is_float {
                    let v: f64 = slice.parse().map_err(|_| ParseError {
                        pos: start,
                        message: format!("invalid float literal '{slice}'"),
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::FloatLit(v),
                        pos: start,
                    });
                } else {
                    let v: i64 = slice.parse().map_err(|_| ParseError {
                        pos: start,
                        message: format!("invalid integer literal '{slice}'"),
                    })?;
                    tokens.push(Token {
                        kind: TokenKind::IntLit(v),
                        pos: start,
                    });
                }
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                while pos < len && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                    pos += 1;
                }
                let word = &input[start..pos];
                let kind = keyword_or_ident(word);
                tokens.push(Token { kind, pos: start });
            }
            other => {
                return Err(ParseError {
                    pos: start,
                    message: format!("unexpected character '{}'", other as char),
                });
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        pos: len,
    });
    Ok(tokens)
}

fn keyword_or_ident(word: &str) -> TokenKind {
    match word.to_ascii_uppercase().as_str() {
        "SELECT" => TokenKind::Select,
        "DISTINCT" => TokenKind::Distinct,
        "FROM" => TokenKind::From,
        "WHERE" => TokenKind::Where,
        "AS" => TokenKind::As,
        "JOIN" => TokenKind::Join,
        "INNER" => TokenKind::Inner,
        "LEFT" => TokenKind::Left,
        "RIGHT" => TokenKind::Right,
        "FULL" => TokenKind::Full,
        "OUTER" => TokenKind::Outer,
        "CROSS" => TokenKind::Cross,
        "ON" => TokenKind::On,
        "GROUP" => TokenKind::Group,
        "BY" => TokenKind::By,
        "HAVING" => TokenKind::Having,
        "ORDER" => TokenKind::Order,
        "ASC" => TokenKind::Asc,
        "DESC" => TokenKind::Desc,
        "NULLS" => TokenKind::Nulls,
        "FIRST" => TokenKind::First,
        "LAST" => TokenKind::Last,
        "LIMIT" => TokenKind::Limit,
        "OFFSET" => TokenKind::Offset,
        "AND" => TokenKind::And,
        "OR" => TokenKind::Or,
        "NOT" => TokenKind::Not,
        "IS" => TokenKind::Is,
        "NULL" => TokenKind::Null,
        "TRUE" => TokenKind::True,
        "FALSE" => TokenKind::False,
        "IN" => TokenKind::In,
        "BETWEEN" => TokenKind::Between,
        "EXPLAIN" => TokenKind::Explain,
        "COSTS" => TokenKind::Costs,
        "OFF" => TokenKind::Off,
        _ => TokenKind::Ident(word.to_ascii_lowercase()),
    }
}
