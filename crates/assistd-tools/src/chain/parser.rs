//! Tokenizer and recursive-descent parser producing a [`Chain`].

use std::fmt;
use std::iter::Peekable;
use std::vec::IntoIter;

use thiserror::Error;

use super::{Chain, Word};

/// Most `|`, `&&`, `||`, and `;` operators one command line may contain.
pub const MAX_OPERATORS: usize = 128;

/// Error returned by [`parse_chain`] when the input cannot be parsed.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ParseError {
    #[error("empty command")]
    Empty,
    #[error("unterminated quoted string")]
    UnterminatedQuote,
    #[error("unexpected operator '{0}' at start of expression")]
    UnexpectedOperator(&'static str),
    #[error("trailing operator '{0}'")]
    TrailingOperator(&'static str),
    #[error("empty command between operators")]
    EmptyCommand,
    #[error("{0}")]
    Unsupported(&'static str),
    #[error("{0} is not supported")]
    Redirection(Redirection),
    #[error(
        "'\\|' outside quotes: the '|' opened a pipeline and the '\\' stayed \
         on the previous word"
    )]
    UnquotedAlternation,
    #[error("'$' and backtick expansion is not supported")]
    Expansion,
    #[error("a newline outside quotes is not supported")]
    Newline,
    #[error("'#' comments are not supported")]
    Comment,
    #[error("a backslash-escaped space is not supported")]
    EscapedSpace,
    #[error("more than {MAX_OPERATORS} operators in one command line")]
    TooManyOperators,
}

/// Which redirection the line asked for; each shape has a different
/// alternative to suggest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Redirection {
    Output,
    Append,
    Input,
    HereDoc,
    Stderr,
}

impl fmt::Display for Redirection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Redirection::Output => "output redirection ('>')",
            Redirection::Append => "append redirection ('>>')",
            Redirection::Input => "input redirection ('<')",
            Redirection::HereDoc => "here-document / here-string ('<<', '<<<')",
            Redirection::Stderr => "stderr redirection ('2>', '2>&1', '&>')",
        };
        f.write_str(s)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Word(Word),
    Op(Op),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Pipe,
    Or,
    And,
    Seq,
}

impl Op {
    fn as_str(self) -> &'static str {
        match self {
            Op::Pipe => "|",
            Op::Or => "||",
            Op::And => "&&",
            Op::Seq => ";",
        }
    }
}

/// A double-quoted stretch of a word as read.
struct DoubleQuoted {
    /// The offset past its closing quote.
    end: usize,
    /// Whether it holds a `$` that bash would expand.
    holds_expansion: bool,
}

/// Parse a command line into a [`Chain`]: `;` binds loosest, then `&&`/`||`, then `|`, all
/// left-associative as in bash, with a trailing `;` allowed. Fails on shell syntax that would
/// otherwise pass as literal text, and past [`MAX_OPERATORS`].
pub fn parse_chain(input: &str) -> Result<Chain, ParseError> {
    let tokens = tokenize(input)?;
    if tokens.is_empty() {
        return Err(ParseError::Empty);
    }
    if count_operators(&tokens) > MAX_OPERATORS {
        return Err(ParseError::TooManyOperators);
    }
    Parser {
        tokens: tokens.into_iter().peekable(),
    }
    .parse_seq()
}

fn tokenize(input: &str) -> Result<Vec<Token>, ParseError> {
    let input = input.trim_ascii();
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        let c = bytes[i];
        match c {
            b'\n' => return Err(ParseError::Newline),
            _ if c.is_ascii_whitespace() => i += 1,
            b'|' => {
                if bytes.get(i + 1) == Some(&b'|') {
                    tokens.push(Token::Op(Op::Or));
                    i += 2;
                } else if follows_unquoted_backslash(&tokens) {
                    return Err(ParseError::UnquotedAlternation);
                } else {
                    tokens.push(Token::Op(Op::Pipe));
                    i += 1;
                }
            }
            b'&' => {
                if bytes.get(i + 1) == Some(&b'&') {
                    tokens.push(Token::Op(Op::And));
                    i += 2;
                } else if bytes.get(i + 1) == Some(&b'>') {
                    return Err(ParseError::Redirection(Redirection::Stderr));
                } else {
                    return Err(ParseError::Unsupported(
                        "'&' (background) not supported; only '&&' is",
                    ));
                }
            }
            b';' => {
                tokens.push(Token::Op(Op::Seq));
                i += 1;
            }
            b'>' | b'<' => {
                let Some(next) = discarded_stderr_end(&tokens, input, i) else {
                    return Err(ParseError::Redirection(redirection_kind(&tokens, bytes, i)));
                };
                tokens.pop();
                i = next;
            }
            _ => {
                let (word, next) = read_word(input, i)?;
                tokens.push(Token::Word(word));
                i = next;
            }
        }
    }

    Ok(tokens)
}

fn count_operators(tokens: &[Token]) -> usize {
    tokens.iter().filter(|t| matches!(t, Token::Op(_))).count()
}

/// An unquoted `a\|b` is a BRE alternation that the pipe would silently
/// split into two commands.
fn follows_unquoted_backslash(tokens: &[Token]) -> bool {
    matches!(tokens.last(), Some(Token::Word(w)) if !w.quoted && w.text.ends_with('\\'))
}

/// The offset just past a `2>/dev/null` whose `>` is at `i`. It is dropped
/// rather than rejected: a command's stderr is reported either way.
fn discarded_stderr_end(tokens: &[Token], input: &str, i: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let fd_adjacent = bytes[..i].last() == Some(&b'2')
        && matches!(tokens.last(), Some(Token::Word(w)) if !w.quoted && w.text == "2");
    if bytes[i] != b'>' || !fd_adjacent {
        return None;
    }
    let target_start = bytes[i + 1..]
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map(|offset| i + 1 + offset)?;
    let (target, next) = read_word(input, target_start).ok()?;
    (target.text == "/dev/null").then_some(next)
}

/// Classify the redirection starting at `i`. An unquoted `1` or `2` word
/// just before `>` is a file-descriptor prefix, making it a stderr redirect.
fn redirection_kind(tokens: &[Token], bytes: &[u8], i: usize) -> Redirection {
    let fd_prefixed = matches!(
        tokens.last(),
        Some(Token::Word(w)) if !w.quoted && matches!(w.text.as_str(), "1" | "2")
    );
    match bytes[i] {
        b'>' if fd_prefixed => Redirection::Stderr,
        b'>' if bytes.get(i + 1) == Some(&b'>') => Redirection::Append,
        b'>' => Redirection::Output,
        _ if bytes.get(i + 1) == Some(&b'<') => Redirection::HereDoc,
        _ => Redirection::Input,
    }
}

/// Read the word at `start`, returning it with quotes resolved and the offset past it.
/// Single quotes are literal; in double quotes `\` escapes `"`, `\`, `$` and a backtick,
/// as in bash; unquoted it escapes a quote or `;`, is refused before a space, else literal.
fn read_word(input: &str, start: usize) -> Result<(Word, usize), ParseError> {
    let bytes = input.as_bytes();
    let mut text = String::new();
    let mut quoted = false;
    let mut quoted_dollar = false;
    let mut i = start;

    while i < bytes.len() {
        match bytes[i] {
            b'\'' => {
                quoted = true;
                i = read_single_quoted(input, i + 1, &mut text)?;
            }
            b'"' => {
                quoted = true;
                let body = read_double_quoted(input, i + 1, &mut text)?;
                quoted_dollar |= body.holds_expansion;
                i = body.end;
            }
            c if c.is_ascii_whitespace() => break,
            b'|' | b'&' | b';' | b'>' | b'<' => break,
            b'`' => return Err(ParseError::Expansion),
            b'$' if begins_expansion(bytes.get(i + 1)) => return Err(ParseError::Expansion),
            b'#' if i == start => return Err(ParseError::Comment),
            b'\\' if matches!(bytes.get(i + 1), Some(b' ' | b'\t')) => {
                return Err(ParseError::EscapedSpace);
            }
            b'\\' if matches!(bytes.get(i + 1), Some(b'\'' | b'"' | b';')) => {
                text.push(bytes[i + 1] as char);
                i += 2;
            }
            _ => i = push_char(input, i, &mut text),
        }
    }

    let written = &input[start..i];
    let word = Word {
        text,
        quoted,
        home_prefixed: written == "~" || written.starts_with("~/"),
        quoted_dollar,
    };
    Ok((word, i))
}

/// Whether bash expands a `$` followed by `next`. Before anything else it
/// stands for itself, as in the regex `foo$`.
fn begins_expansion(next: Option<&u8>) -> bool {
    next.is_some_and(|b| b.is_ascii_alphanumeric() || b"_{(?!#$*@-'\"".contains(b))
}

/// Whether bash expands a `$` followed by `next` inside double quotes, where a quote
/// after it is text.
fn begins_quoted_expansion(next: Option<&u8>) -> bool {
    begins_expansion(next) && !matches!(next, Some(b'\'' | b'"'))
}

/// Append the single-quoted body starting at `begin`; returns the offset
/// past the closing quote.
fn read_single_quoted(input: &str, begin: usize, text: &mut String) -> Result<usize, ParseError> {
    let bytes = input.as_bytes();
    let mut i = begin;
    while i < bytes.len() && bytes[i] != b'\'' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err(ParseError::UnterminatedQuote);
    }
    text.push_str(&input[begin..i]);
    Ok(i + 1)
}

/// Append the double-quoted body starting at `i`.
fn read_double_quoted(
    input: &str,
    mut i: usize,
    text: &mut String,
) -> Result<DoubleQuoted, ParseError> {
    let bytes = input.as_bytes();
    let mut holds_expansion = false;
    while i < bytes.len() && bytes[i] != b'"' {
        if bytes[i] == b'\\' && matches!(bytes.get(i + 1), Some(b'"' | b'\\' | b'$' | b'`')) {
            text.push(bytes[i + 1] as char);
            i += 2;
        } else {
            holds_expansion |= bytes[i] == b'$' && begins_quoted_expansion(bytes.get(i + 1));
            i = push_char(input, i, text);
        }
    }
    if i >= bytes.len() {
        return Err(ParseError::UnterminatedQuote);
    }
    Ok(DoubleQuoted {
        end: i + 1,
        holds_expansion,
    })
}

fn push_char(input: &str, i: usize, text: &mut String) -> usize {
    let ch = input[i..].chars().next().unwrap();
    text.push(ch);
    i + ch.len_utf8()
}

type ParseFn<T> = fn(&mut Parser) -> Result<T, ParseError>;

struct Parser {
    tokens: Peekable<IntoIter<Token>>,
}

impl Parser {
    fn peek_op(&mut self) -> Option<Op> {
        match self.tokens.peek() {
            Some(Token::Op(op)) => Some(*op),
            _ => None,
        }
    }

    fn parse_seq(&mut self) -> Result<Chain, ParseError> {
        let mut left = self.parse_andor()?;
        while self.peek_op() == Some(Op::Seq) {
            self.tokens.next();
            if self.tokens.peek().is_none() {
                break;
            }
            let right = self.operand(Op::Seq, Self::parse_andor)?;
            left = Chain::Seq(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_andor(&mut self) -> Result<Chain, ParseError> {
        let mut left = self.parse_pipe()?;
        while let Some(op @ (Op::And | Op::Or)) = self.peek_op() {
            self.tokens.next();
            let right = self.operand(op, Self::parse_pipe)?;
            let join = if op == Op::And { Chain::And } else { Chain::Or };
            left = join(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_pipe(&mut self) -> Result<Chain, ParseError> {
        let mut left = self.parse_cmd()?;
        while self.peek_op() == Some(Op::Pipe) {
            self.tokens.next();
            let right = self.operand(Op::Pipe, Self::parse_argv)?;
            left = Chain::Pipe(Box::new(left), right);
        }
        Ok(left)
    }

    /// Parse the right-hand side of `op`, which must begin with a word.
    fn operand<T>(&mut self, op: Op, parse: ParseFn<T>) -> Result<T, ParseError> {
        match self.tokens.peek() {
            None => Err(ParseError::TrailingOperator(op.as_str())),
            Some(Token::Op(_)) => Err(ParseError::EmptyCommand),
            Some(Token::Word(_)) => parse(self),
        }
    }

    fn parse_cmd(&mut self) -> Result<Chain, ParseError> {
        self.parse_argv().map(Chain::Command)
    }

    fn parse_argv(&mut self) -> Result<Vec<Word>, ParseError> {
        let mut argv = Vec::new();
        while let Some(Token::Word(w)) = self.tokens.next_if(|t| matches!(t, Token::Word(_))) {
            argv.push(w);
        }
        if argv.is_empty() {
            return Err(match self.peek_op() {
                Some(op) => ParseError::UnexpectedOperator(op.as_str()),
                None => ParseError::Empty,
            });
        }
        Ok(argv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(args: &[&str]) -> Vec<Word> {
        args.iter().copied().map(Word::bare).collect()
    }

    fn cmd(args: &[&str]) -> Chain {
        Chain::Command(argv(args))
    }

    fn pipe(l: Chain, r: &[&str]) -> Chain {
        Chain::Pipe(Box::new(l), argv(r))
    }

    fn and(l: Chain, r: Chain) -> Chain {
        Chain::And(Box::new(l), Box::new(r))
    }

    fn or(l: Chain, r: Chain) -> Chain {
        Chain::Or(Box::new(l), Box::new(r))
    }

    fn seq(l: Chain, r: Chain) -> Chain {
        Chain::Seq(Box::new(l), Box::new(r))
    }

    fn bare(text: &str) -> Token {
        Token::Word(Word::bare(text))
    }

    fn quoted(text: &str) -> Token {
        Token::Word(Word::quoted(text))
    }

    fn op(op: Op) -> Token {
        Token::Op(op)
    }

    #[test]
    fn tokenize_splits_words_and_prefers_two_char_operators() {
        for (line, expected) in [
            ("cat log.txt", vec![bare("cat"), bare("log.txt")]),
            (
                "a && b || c",
                vec![bare("a"), op(Op::And), bare("b"), op(Op::Or), bare("c")],
            ),
            (
                "a | b || c",
                vec![bare("a"), op(Op::Pipe), bare("b"), op(Op::Or), bare("c")],
            ),
        ] {
            assert_eq!(tokenize(line), Ok(expected), "{line:?}");
        }
    }

    #[test]
    fn tokenize_strips_quotes_and_marks_the_word_quoted() {
        for (line, expected) in [
            ("echo 'a|b'", vec![bare("echo"), quoted("a|b")]),
            ("echo \"a|b\"", vec![bare("echo"), quoted("a|b")]),
            (
                "echo \"he said \\\"hi\\\"\"",
                vec![bare("echo"), quoted("he said \"hi\"")],
            ),
            (r#"echo "a\\b""#, vec![bare("echo"), quoted(r"a\b")]),
            (
                r#"bash "echo \"\$F\" \`date\` \n""#,
                vec![bare("bash"), quoted(r#"echo "$F" `date` \n"#)],
            ),
            (
                r#"write f 'it'\''s "x" $HOME'"#,
                vec![bare("write"), bare("f"), quoted(r#"it's "x" $HOME"#)],
            ),
            (
                r#"echo \"hi\" {} \;"#,
                vec![bare("echo"), bare("\"hi\""), bare("{}"), bare(";")],
            ),
            (
                "grep '.*ERROR' log.txt",
                vec![bare("grep"), quoted(".*ERROR"), bare("log.txt")],
            ),
        ] {
            assert_eq!(tokenize(line), Ok(expected), "{line:?}");
        }
    }

    #[test]
    fn tokenize_rejects_unterminated_quotes() {
        for line in ["echo 'abc", "echo \"abc"] {
            assert_eq!(
                tokenize(line),
                Err(ParseError::UnterminatedQuote),
                "{line:?}"
            );
        }
    }

    #[test]
    fn tokenize_rejects_single_ampersand() {
        assert!(matches!(tokenize("a & b"), Err(ParseError::Unsupported(_))));
    }

    #[test]
    fn tokenize_catches_unquoted_bre_alternation() {
        assert_eq!(
            tokenize(r"grep -r TODO\|FIXME AGENTS.md"),
            Err(ParseError::UnquotedAlternation)
        );
        assert_eq!(
            tokenize(r#"grep -r "TODO\|FIXME" AGENTS.md"#),
            Ok(vec![
                bare("grep"),
                bare("-r"),
                quoted(r"TODO\|FIXME"),
                bare("AGENTS.md")
            ])
        );
    }

    #[test]
    fn tokenize_rejects_redirection() {
        for (line, expected) in [
            ("echo hi > out", Redirection::Output),
            ("echo hi >> out", Redirection::Append),
            ("cat < in", Redirection::Input),
            ("cat <<< text", Redirection::HereDoc),
            ("wm list 2>&1", Redirection::Stderr),
            ("grep x f 2>err.log", Redirection::Stderr),
            ("grep x f 2>>/dev/null", Redirection::Stderr),
            ("echo 2 >/dev/null", Redirection::Stderr),
            ("ls &> out", Redirection::Stderr),
        ] {
            assert_eq!(
                tokenize(line),
                Err(ParseError::Redirection(expected)),
                "wrong classification for {line:?}"
            );
        }
    }

    #[test]
    fn tokenize_rejects_shell_syntax_it_would_pass_as_text() {
        for (line, expected) in [
            ("cat $HOME/x", ParseError::Expansion),
            ("cat ${HOME}/x", ParseError::Expansion),
            ("echo a$(date)", ParseError::Expansion),
            ("echo `date`", ParseError::Expansion),
            ("sort -t$'\\t' f", ParseError::Expansion),
            ("ls\ncat f", ParseError::Newline),
            ("ls &&\n cat f", ParseError::Newline),
            ("# list it\nls", ParseError::Comment),
            ("ls # list it", ParseError::Comment),
            (r"cat my\ file.txt", ParseError::EscapedSpace),
        ] {
            assert_eq!(tokenize(line), Err(expected), "{line:?}");
        }
    }

    #[test]
    fn tokenize_keeps_the_same_characters_where_bash_reads_them_as_text() {
        for (line, expected) in [
            ("grep foo$ f", vec![bare("grep"), bare("foo$"), bare("f")]),
            (
                "bash \"echo `date` # x\ny\"",
                vec![bare("bash"), quoted("echo `date` # x\ny")],
            ),
            (
                "echo '$HOME' a#b",
                vec![bare("echo"), quoted("$HOME"), bare("a#b")],
            ),
            (r"grep a\.b f", vec![bare("grep"), bare(r"a\.b"), bare("f")]),
            ("\n ls\r\n", vec![bare("ls")]),
        ] {
            assert_eq!(tokenize(line), Ok(expected), "{line:?}");
        }
    }

    #[test]
    fn tokenize_marks_what_quotes_leave_to_expand() {
        for (line, text, home_prefixed, quoted_dollar) in [
            ("cat ~/dir/\"it's a b\"", "~/dir/it's a b", true, false),
            ("cat \"~/a b\"", "~/a b", false, false),
            ("cat ~\"/a b\"", "~/a b", false, false),
            ("wc \"$HOME/a b\"", "$HOME/a b", false, true),
            ("bash \"echo ${F}\"", "echo ${F}", false, true),
            ("grep \"\\$HOME\"", "$HOME", false, false),
            ("grep '$HOME'", "$HOME", false, false),
            ("grep \"^a$|b$\"", "^a$|b$", false, false),
        ] {
            let expected = Token::Word(Word {
                text: text.to_owned(),
                quoted: true,
                home_prefixed,
                quoted_dollar,
            });
            assert_eq!(
                tokenize(line).map(|mut tokens| tokens.pop()),
                Ok(Some(expected)),
                "{line:?}"
            );
        }
    }

    #[test]
    fn tokenize_drops_stderr_sent_to_dev_null() {
        for (line, expected) in [
            (
                "grep x f 2>/dev/null",
                vec![bare("grep"), bare("x"), bare("f")],
            ),
            (
                "grep x f 2> /dev/null",
                vec![bare("grep"), bare("x"), bare("f")],
            ),
            (
                "grep x f 2>/dev/null | head",
                vec![
                    bare("grep"),
                    bare("x"),
                    bare("f"),
                    op(Op::Pipe),
                    bare("head"),
                ],
            ),
            (
                "ls 2>/dev/null; cat f",
                vec![bare("ls"), op(Op::Seq), bare("cat"), bare("f")],
            ),
        ] {
            assert_eq!(tokenize(line), Ok(expected), "{line:?}");
        }
    }

    #[test]
    fn parse_builds_the_precedence_tree() {
        for (line, expected) in [
            ("cat notes.md", cmd(&["cat", "notes.md"])),
            (
                "cat a | grep b | wc -l",
                pipe(pipe(cmd(&["cat", "a"]), &["grep", "b"]), &["wc", "-l"]),
            ),
            ("a | b && c", and(pipe(cmd(&["a"]), &["b"]), cmd(&["c"]))),
            ("a && b | c", and(cmd(&["a"]), pipe(cmd(&["b"]), &["c"]))),
            (
                "a && b && c",
                and(and(cmd(&["a"]), cmd(&["b"])), cmd(&["c"])),
            ),
            (
                "a && b || c",
                or(and(cmd(&["a"]), cmd(&["b"])), cmd(&["c"])),
            ),
            (
                "a ; b && c",
                seq(cmd(&["a"]), and(cmd(&["b"]), cmd(&["c"]))),
            ),
            ("echo a;", cmd(&["echo", "a"])),
        ] {
            assert_eq!(parse_chain(line), Ok(expected), "{line:?}");
        }
    }

    #[test]
    fn parse_rejects_malformed_chains() {
        for (line, expected) in [
            ("", ParseError::Empty),
            ("   ", ParseError::Empty),
            ("a |", ParseError::TrailingOperator("|")),
            ("a &&", ParseError::TrailingOperator("&&")),
            ("a ||", ParseError::TrailingOperator("||")),
            ("| a", ParseError::UnexpectedOperator("|")),
            ("a ;; b", ParseError::EmptyCommand),
            ("a | | b", ParseError::EmptyCommand),
            ("a && | b", ParseError::EmptyCommand),
        ] {
            assert_eq!(parse_chain(line), Err(expected), "{line:?}");
        }
    }

    #[test]
    fn parse_caps_the_operator_count() {
        let at_limit = "echo; ".repeat(MAX_OPERATORS);
        assert!(parse_chain(&at_limit).is_ok());
        let past_limit = "echo && ".repeat(MAX_OPERATORS + 1) + "echo";
        assert_eq!(parse_chain(&past_limit), Err(ParseError::TooManyOperators));
    }
}
