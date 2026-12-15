use crate::analog_formula::AnalogFormula;
use crate::compile_graph::{
    CompileGraph, CompileLink, CompileNode, Direction, EdgeRef, LinkType, LoopWriteMode, Lut1Stage,
    Lut2Stage, NodeIdx, NodeState, NodeType, PortAnnotation, TypedInput,
};
use crate::signal_type::SignalType;
use crate::string_replacer::StringReplacer;
use crate::CompilerOptions;
use indexmap::IndexMap;
use itertools::Itertools;
use mchprs_blocks::blocks::{ComparatorMode, Instrument};
use rustc_hash::FxHashMap;
use std::iter::Peekable;
use std::str::CharIndices;
use std::{fmt, vec};

fn dump_node_name(f: &mut impl fmt::Write, ctx: &FmtContext<'_>, node_idx: NodeIdx) -> fmt::Result {
    write!(f, "%")?;
    if let Some(name) = &ctx.graph[node_idx].name {
        write!(f, "{}", name)
    } else {
        write!(f, "{}", node_idx.index())
    }
}

fn dump_edge(
    f: &mut fmt::Formatter<'_>,
    ctx: &FmtContext<'_>,
    src: NodeIdx,
    weight: &CompileLink,
) -> fmt::Result {
    dump_node_name(f, ctx, src)?;
    write!(f, ":{}", weight.ss)
}

fn dump_edges<'a>(
    f: &mut fmt::Formatter<'_>,
    ctx: &FmtContext<'_>,
    edges: impl Iterator<Item = EdgeRef<'a, CompileLink, u32>>,
) -> fmt::Result {
    write!(f, "[")?;
    let mut first = true;
    for edge in edges {
        if !first {
            write!(f, ", ")?;
        } else {
            first = false;
        }
        dump_edge(f, ctx, edge.source(), edge.weight())?;
    }
    write!(f, "]")
}

fn dump_ss_list(f: &mut impl fmt::Write, values: &[u8]) -> fmt::Result {
    write!(f, "[")?;
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            write!(f, ", ")?;
        }
        write!(f, "{}", value)?;
    }
    write!(f, "]")
}

struct FmtContext<'a> {
    graph: &'a CompileGraph,
    node_idx: NodeIdx,
}

impl<'a> FmtContext<'a> {
    fn node(&self) -> &CompileNode {
        &self.graph[self.node_idx]
    }
}

struct SideInputFormatter<'a> {
    ctx: &'a FmtContext<'a>,
}

impl<'a> fmt::Display for SideInputFormatter<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let default_inputs = self
            .ctx
            .graph
            .edges(self.ctx.node_idx, Direction::Incoming)
            .filter(|edge| edge.weight().ty == LinkType::Side);
        dump_edges(f, self.ctx, default_inputs)
    }
}

struct DefaultInputFormatter<'a> {
    ctx: &'a FmtContext<'a>,
}

impl<'a> fmt::Display for DefaultInputFormatter<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let default_inputs = self
            .ctx
            .graph
            .edges(self.ctx.node_idx, Direction::Incoming)
            .filter(|edge| edge.weight().ty == LinkType::Default);
        dump_edges(f, self.ctx, default_inputs)
    }
}

struct InputFormatter<'a> {
    ctx: &'a FmtContext<'a>,
}

struct FarInputFormatter(Option<u8>);

impl fmt::Display for FarInputFormatter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(ss) => write!(f, "{}", ss),
            None => write!(f, "none"),
        }
    }
}

impl<'a> InputFormatter<'a> {
    fn default_inputs(&self) -> DefaultInputFormatter<'a> {
        DefaultInputFormatter { ctx: self.ctx }
    }

    fn side_inputs(&self) -> SideInputFormatter<'a> {
        SideInputFormatter { ctx: self.ctx }
    }
}

fn dump_node(f: &mut impl fmt::Write, ctx: &FmtContext<'_>) -> fmt::Result {
    let node = ctx.node();
    let inputs = InputFormatter { ctx };

    write!(f, "  ")?;
    dump_node_name(f, ctx, ctx.node_idx)?;
    write!(f, " = ")?;

    match &node.ty {
        NodeType::Repeater {
            delay,
            facing_diode,
        } => write!(
            f,
            "repeater {}, {}, {}, {}, {}, {}",
            delay,
            facing_diode,
            node.state.repeater_locked,
            node.state.powered,
            inputs.default_inputs(),
            inputs.side_inputs(),
        ),
        NodeType::Torch => write!(
            f,
            "torch {}, {}",
            node.state.powered,
            inputs.default_inputs()
        ),
        NodeType::Comparator {
            mode,
            far_input,
            facing_diode,
        } => write!(
            f,
            "comparator {}, {}, {}, {}, {}, {}",
            mode,
            FarInputFormatter(*far_input),
            facing_diode,
            node.state.output_strength,
            inputs.default_inputs(),
            inputs.side_inputs(),
        ),
        NodeType::Lamp => write!(
            f,
            "lamp {}, {}",
            node.state.powered,
            inputs.default_inputs()
        ),
        NodeType::Button => write!(f, "button {}", node.state.powered),
        NodeType::Lever => write!(f, "lever {}", node.state.powered),
        NodeType::PressurePlate => write!(f, "pressure_plate {}", node.state.powered),
        NodeType::Trapdoor => write!(
            f,
            "trapdoor {}, {}",
            node.state.powered,
            inputs.default_inputs()
        ),
        NodeType::Wire => write!(
            f,
            "wire {}, {}",
            node.state.output_strength,
            inputs.default_inputs()
        ),
        NodeType::Constant => write!(f, "constant {}", node.state.output_strength),
        NodeType::NoteBlock { instrument, note } => {
            write!(
                f,
                "note_block {}, {}, {}",
                instrument,
                note,
                inputs.default_inputs()
            )
        }
        NodeType::AnalogLut1 {
            table,
            stages,
            delay,
            sampled,
        } => {
            // Normalize invariant-violating hand-built nodes so the
            // dump at least parses back: no stages means sampled,
            // and staged delay is the stage count.
            let sampled = &(*sampled || stages.is_empty());
            let delay = &if *sampled {
                (*delay).max(1)
            } else {
                stages.len() as u8
            };
            let simple = *delay == 1
                && !sampled
                && stages.len() == 1
                && stages[0].base == 0
                && stages[0].decay == 0;
            write!(f, "analog_lut1 {}, ", node.state.output_strength)?;
            if simple {
                dump_ss_list(f, table)?;
                write!(f, ", ")?;
                dump_ss_list(f, &stages[0].contributions)?;
            } else {
                write!(
                    f,
                    "delay {}, {}, ",
                    delay,
                    if *sampled { "sampled" } else { "staged" }
                )?;
                dump_ss_list(f, table)?;
                for stage in stages {
                    write!(f, ", {}, {}, ", stage.base, stage.decay)?;
                    dump_ss_list(f, &stage.contributions)?;
                }
            }
            write!(f, ", {}", inputs.default_inputs())
        }
        NodeType::AnalogLut2 {
            table,
            stages,
            delay,
            sampled,
        } => {
            let sampled = &(*sampled || stages.is_empty());
            let delay = &if *sampled {
                (*delay).max(1)
            } else {
                stages.len() as u8
            };
            let simple = *delay == 1 && !sampled && stages.len() == 1;
            write!(f, "analog_lut2 {}, ", node.state.output_strength)?;
            if !simple {
                write!(
                    f,
                    "delay {}, {}, ",
                    delay,
                    if *sampled { "sampled" } else { "staged" }
                )?;
            }
            if *sampled {
                match AnalogFormula::fit(table) {
                    Some(formula) => write!(f, "{}", formula.name())?,
                    None => {
                        write!(f, "table, ")?;
                        dump_ss_list(f, &**table)?;
                    }
                }
            } else {
                for (i, stage) in stages.iter().enumerate() {
                    if i != 0 {
                        write!(f, ", ")?;
                    }
                    match stage {
                        Lut2Stage::Contributions {
                            base,
                            contributions_a,
                            contributions_b,
                        } => {
                            write!(f, "contrib, {}, ", base)?;
                            dump_ss_list(f, contributions_a)?;
                            write!(f, ", ")?;
                            dump_ss_list(f, contributions_b)?;
                        }
                        Lut2Stage::ThresholdBank(first_table) => {
                            match AnalogFormula::fit(first_table) {
                                Some(formula) => write!(f, "{}", formula.name())?,
                                None => {
                                    write!(f, "table, ")?;
                                    dump_ss_list(f, &**first_table)?;
                                }
                            }
                        }
                        Lut2Stage::Lut1(stage) => {
                            write!(f, "{}, {}, ", stage.base, stage.decay)?;
                            dump_ss_list(f, &stage.contributions)?;
                        }
                    }
                }
            }
            write!(f, ", {}, {}", inputs.default_inputs(), inputs.side_inputs())
        }
        NodeType::TypedLut {
            table,
            inputs: typed_inputs,
            delay,
            group,
        } => {
            write!(
                f,
                "typed_lut {}, delay {}, {}, inputs {}, ",
                node.state.output_strength,
                (*delay).max(1),
                group,
                typed_inputs.len()
            )?;
            dump_ss_list(f, table)?;
            for input in typed_inputs.iter() {
                write!(f, ", ")?;
                dump_ss_list(f, &input.group_of)?;
            }
            // Inputs in slot order; the parser reassigns slots by
            // list position.
            let mut slot_edges: Vec<_> = ctx
                .graph
                .edges(ctx.node_idx, Direction::Incoming)
                .filter(|edge| edge.weight().slot.is_some())
                .collect();
            slot_edges.sort_by_key(|edge| edge.weight().slot.unwrap());
            write!(f, ", [")?;
            for (i, edge) in slot_edges.iter().enumerate() {
                if i != 0 {
                    write!(f, ", ")?;
                }
                dump_node_name(f, ctx, edge.source())?;
                write!(f, ":0")?;
            }
            write!(f, "]")
        }
        NodeType::Adder {
            width,
            mode,
            output_bit,
            group,
            input_delays,
        } => {
            write!(
                f,
                "adder {}, {}, {}, {}, {}, [",
                node.state.output_strength,
                width,
                mode.code(),
                output_bit,
                group
            )?;
            for (i, delay) in input_delays.iter().enumerate() {
                if i != 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", delay)?;
            }
            let mut slot_edges: Vec<_> = ctx
                .graph
                .edges(ctx.node_idx, Direction::Incoming)
                .filter(|edge| edge.weight().slot.is_some())
                .collect();
            slot_edges.sort_by_key(|edge| edge.weight().slot.unwrap());
            write!(f, "], [")?;
            for (i, edge) in slot_edges.iter().enumerate() {
                if i != 0 {
                    write!(f, ", ")?;
                }
                dump_node_name(f, ctx, edge.source())?;
                write!(f, ":0")?;
            }
            write!(f, "]")
        }
        NodeType::LoopMemory {
            slots,
            offset,
            group,
            write_offset,
            transform,
            write_mode,
            write_pulse_extends,
            read_normal_priority,
            invert_period,
        } => {
            write!(
                f,
                "loop_memory {}, {}, ",
                node.state.output_strength, offset
            )?;
            dump_ss_list(f, slots)?;
            write!(f, ", ")?;
            dump_ss_list(f, transform)?;
            write!(f, ", {}, ", group)?;
            match write_offset {
                Some(write_offset) => write!(f, "{}", write_offset)?,
                None => write!(f, "none")?,
            }
            // Write mode code (LoopWriteMode::code, +8 if the
            // replaced element extends short pulses).
            let mode_code = write_mode.code()
                + if *write_pulse_extends { 8 } else { 0 }
                + if *read_normal_priority { 16 } else { 0 }
                + if *invert_period > 0 { 32 } else { 0 };
            if *write_mode == LoopWriteMode::Subtract {
                write!(f, ", {}, {}", mode_code, inputs.side_inputs())
            } else {
                write!(f, ", {}, {}", mode_code, inputs.default_inputs())
            }
        }
    }?;

    if !node.block.is_empty() {
        write!(f, "  # Loc: ")?;
        for (idx, (pos, _)) in node.block.iter().copied().enumerate() {
            if idx != 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", pos)?;
        }
    }

    Ok(())
}

fn dump_string(f: &mut impl fmt::Write, value: &str) -> fmt::Result {
    write!(f, "\"")?;
    for c in value.chars() {
        if c == '"' || c == '\\' {
            write!(f, "\\")?;
        }
        write!(f, "{c}")?;
    }
    write!(f, "\"")
}

pub fn dump_graph(f: &mut impl fmt::Write, graph: &CompileGraph, name: &str) -> fmt::Result {
    writeln!(f, "circuit @{} {{", name)?;
    for node_idx in graph.node_indices() {
        let ctx = FmtContext { graph, node_idx };
        dump_node(f, &ctx)?;
        writeln!(f)?;
    }
    // Port annotations round-trip as `port` lines carrying the
    // full type definition, so a dump fed back in reproduces cone
    // abstraction boundaries (custom types included).
    for node_idx in graph.node_indices() {
        let node = &graph[node_idx];
        if let Some(port) = &node.annotations.port {
            write!(f, "  port ")?;
            dump_string(
                f,
                &node
                    .name
                    .clone()
                    .unwrap_or_else(|| node_idx.index().to_string()),
            )?;
            write!(f, " ")?;
            dump_string(f, if port.is_input { "in" } else { "out" })?;
            write!(f, " ")?;
            dump_string(f, &port.name)?;
            write!(f, " ")?;
            dump_string(f, &port.type_name)?;
            write!(f, " ")?;
            dump_string(f, &port.signal_type.to_definition())?;
            write!(f, " ")?;
            dump_string(
                f,
                match port.verified {
                    Some(true) => "verified",
                    Some(false) => "unverified",
                    None => "unknown",
                },
            )?;
            writeln!(f)?;
        }
    }
    write!(f, "}}")
}

struct GraphDumper<'a> {
    graph: &'a CompileGraph,
}

impl<'a> fmt::Display for GraphDumper<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        dump_graph(f, self.graph, "redpiler_dump")
    }
}

pub trait DumpGraph {
    fn dump(&self);
}

impl DumpGraph for CompileGraph {
    fn dump(&self) {
        eprintln!("{}", GraphDumper { graph: self });
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ComponentType {
    Repeater,
    Torch,
    Comparator,
    Lamp,
    Button,
    Lever,
    PressurePlate,
    Trapdoor,
    Wire,
    Constant,
    NoteBlock,
    AnalogLut1,
    AnalogLut2,
    LoopMemory,
    TypedLut,
    BoolLut,
    Adder,
}

impl ComponentType {
    fn simple_node_type(self) -> NodeType {
        match self {
            ComponentType::Torch => NodeType::Torch,
            ComponentType::Lamp => NodeType::Lamp,
            ComponentType::Button => NodeType::Button,
            ComponentType::Lever => NodeType::Lever,
            ComponentType::PressurePlate => NodeType::PressurePlate,
            ComponentType::Trapdoor => NodeType::Trapdoor,
            ComponentType::Wire => NodeType::Wire,
            ComponentType::Constant => NodeType::Constant,
            _ => panic!("not a simple type"),
        }
    }
}

#[derive(PartialEq, Debug, Clone)]
enum TokenType {
    /// The `circuit` keyword
    Circuit,
    /// The `backend_circuit` keyword
    BackendCircuit,
    /// The `test` keyword
    Test,
    /// The `test_args` keyword
    TestArgs,
    /// The `schematic` keyword
    Schematic,
    ComponentType(ComponentType),
    Instrument(Instrument),
    ComparatorMode(ComparatorMode),
    AnalogFormula(AnalogFormula),
    Contrib,
    Table,
    Port,
    Delay,
    Inputs,
    Sampled,
    Staged,
    Bool(bool),
    Int(u32),
    String(String),
    /// %name
    Value(String),
    /// @name
    GlobalValue(String),
    /// The `none` keyword
    None,
    Colon,
    RightBracket,
    LeftBracket,
    RightCurlyBrace,
    LeftCurlyBrace,
    LeftParens,
    RightParens,
    Comma,
    Equals,
}

impl TokenType {
    fn unwrap_value(self) -> String {
        match self {
            TokenType::Value(name) => name,
            _ => unreachable!(),
        }
    }

    fn unwrap_global_value(self) -> String {
        match self {
            TokenType::GlobalValue(name) => name,
            _ => unreachable!(),
        }
    }

    fn unwrap_component_ty(self) -> ComponentType {
        match self {
            TokenType::ComponentType(ty) => ty,
            _ => unreachable!(),
        }
    }

    fn unwrap_int(&self) -> u32 {
        match self {
            TokenType::Int(val) => *val,
            _ => unreachable!(),
        }
    }

    fn unwrap_comparator_mode(self) -> ComparatorMode {
        match self {
            TokenType::ComparatorMode(val) => val,
            _ => unreachable!(),
        }
    }

    fn unwrap_bool(&self) -> bool {
        match self {
            TokenType::Bool(val) => *val,
            _ => unreachable!(),
        }
    }

    fn unwrap_instrument(&self) -> Instrument {
        match self {
            TokenType::Instrument(val) => *val,
            _ => unreachable!(),
        }
    }

    fn unwrap_string(self) -> String {
        match self {
            TokenType::String(val) => val,
            _ => unreachable!(),
        }
    }

    fn friendy_name(&self) -> &'static str {
        use TokenType::*;
        match self {
            Circuit => "circuit keyword",
            BackendCircuit => "backend_circuit keyword",
            Test => "test keyword",
            TestArgs => "test_args keyword",
            Schematic => "schematic keyword",
            ComponentType(_) => "component type",
            Instrument(_) => "instrument",
            ComparatorMode(_) => "comparator mode",
            AnalogFormula(_) => "analog formula",
            Contrib => "contrib keyword",
            Table => "table keyword",
            Port => "port keyword",
            Bool(_) => "boolean",
            Int(_) => "int",
            String(_) => "string",
            Value(_) => "value",
            GlobalValue(_) => "global value",
            None => "none keyword",
            Colon => "':'",
            LeftBracket => "'['",
            RightBracket => "']'",
            LeftCurlyBrace => "'{'",
            RightCurlyBrace => "'}'",
            LeftParens => "'('",
            RightParens => "')'",
            Comma => "','",
            Equals => "'='",
            Delay => "'delay'",
            Inputs => "'inputs'",
            Sampled => "'sampled'",
            Staged => "'staged'",
        }
    }
}

#[derive(PartialEq, Debug)]
struct Token {
    pos: usize,
    ty: TokenType,
}

impl Token {
    fn new(pos: usize, ty: TokenType) -> Self {
        Self { pos, ty }
    }
}

#[derive(Debug)]
pub struct RILParserError {
    /// Byte position from source file
    pub pos: usize,
    pub message: String,
}

impl RILParserError {
    fn new<S: ToString>(pos: usize, message: S) -> Self {
        Self {
            pos,
            message: message.to_string(),
        }
    }

    fn new_expected<S: ToString>(pos: usize, message: S, expected: &[TokenType]) -> Self {
        let expected = expected.iter().map(|token| token.friendy_name()).join(", ");
        Self::new(
            pos,
            format!("{}, expected one of: {}", message.to_string(), expected),
        )
    }
}

type RILParserResult<T> = Result<T, RILParserError>;

struct Lexer<'a> {
    src_iter: Peekable<CharIndices<'a>>,
    tokens: Vec<Token>,
}

impl<'a> Lexer<'a> {
    fn lex(input: &str) -> RILParserResult<Vec<Token>> {
        let mut lexer = Lexer {
            src_iter: input.char_indices().peekable(),
            tokens: Vec::new(),
        };
        while let Some((pos, c)) = lexer.src_iter.peek().cloned() {
            let ty = match c {
                ':' => TokenType::Colon,
                '[' => TokenType::LeftBracket,
                ']' => TokenType::RightBracket,
                '{' => TokenType::LeftCurlyBrace,
                '}' => TokenType::RightCurlyBrace,
                '(' => TokenType::LeftParens,
                ')' => TokenType::RightParens,
                ',' => TokenType::Comma,
                '=' => TokenType::Equals,
                '#' => {
                    lexer.skip_line();
                    continue;
                }
                '%' | '@' => {
                    lexer.src_iter.next();
                    let name = lexer.read_value_ident();
                    let ty = match c {
                        '%' => TokenType::Value(name),
                        '@' => TokenType::GlobalValue(name),
                        _ => unreachable!(),
                    };
                    lexer.tokens.push(Token::new(pos, ty));
                    continue;
                }
                '"' => {
                    let str = lexer.read_string();
                    lexer.tokens.push(Token::new(pos, TokenType::String(str)));
                    continue;
                }
                _ if c.is_whitespace() => {
                    lexer.src_iter.next();
                    continue;
                }
                _ if c.is_ascii_digit() => {
                    lexer.read_int();
                    continue;
                }
                _ if c.is_ascii_alphabetic() => {
                    lexer.read_keyword()?;
                    continue;
                }
                _ => {
                    return Err(RILParserError::new(
                        pos,
                        format!("unexpected character: {}", c),
                    ))
                }
            };
            let token = Token::new(pos, ty);
            lexer.tokens.push(token);
            lexer.src_iter.next();
        }
        Ok(lexer.tokens)
    }

    fn read_string(&mut self) -> String {
        self.src_iter.next();
        let mut str = String::new();
        while let Some(&(_, c)) = self.src_iter.peek() {
            if c == '"' {
                self.src_iter.next();
                break;
            }
            self.src_iter.next();
            if c == '\\' {
                if let Some(&(_, escaped)) = self.src_iter.peek() {
                    str.push(escaped);
                    self.src_iter.next();
                }
            } else {
                str.push(c);
            }
        }
        str
    }

    fn read_value_ident(&mut self) -> String {
        let mut str = String::new();
        while let Some(&(_, c)) = self.src_iter.peek() {
            if !c.is_ascii_digit() && !c.is_ascii_alphabetic() && c != '_' {
                break;
            }
            str.push(c);
            self.src_iter.next();
        }
        str
    }

    fn read_int(&mut self) {
        let pos = self.src_iter.peek().unwrap().0;
        let mut num_string = String::new();
        while let Some((_, c)) = self.src_iter.peek() {
            if !c.is_ascii_digit() {
                break;
            }
            num_string.push(*c);
            self.src_iter.next();
        }
        let num: u32 = num_string.parse().unwrap_or(u32::MAX);
        let token = Token::new(pos, TokenType::Int(num));
        self.tokens.push(token);
    }

    fn read_keyword(&mut self) -> RILParserResult<()> {
        let pos = self.src_iter.peek().unwrap().0;
        let mut word = String::new();
        while let Some(&(_, c)) = self.src_iter.peek() {
            if !c.is_ascii_alphanumeric() && c != '_' {
                break;
            }
            word.push(c);
            self.src_iter.next();
        }

        let ty = match word.as_str() {
            "circuit" => TokenType::Circuit,
            "backend_circuit" => TokenType::BackendCircuit,
            "test" => TokenType::Test,
            "test_args" => TokenType::TestArgs,
            "schematic" => TokenType::Schematic,
            "none" => TokenType::None,
            "repeater" => TokenType::ComponentType(ComponentType::Repeater),
            "torch" => TokenType::ComponentType(ComponentType::Torch),
            "comparator" => TokenType::ComponentType(ComponentType::Comparator),
            "lamp" => TokenType::ComponentType(ComponentType::Lamp),
            "button" => TokenType::ComponentType(ComponentType::Button),
            "lever" => TokenType::ComponentType(ComponentType::Lever),
            "pressure_plate" => TokenType::ComponentType(ComponentType::PressurePlate),
            "trapdoor" => TokenType::ComponentType(ComponentType::Trapdoor),
            "wire" => TokenType::ComponentType(ComponentType::Wire),
            "constant" => TokenType::ComponentType(ComponentType::Constant),
            "note_block" => TokenType::ComponentType(ComponentType::NoteBlock),
            "analog_lut1" => TokenType::ComponentType(ComponentType::AnalogLut1),
            "analog_lut2" => TokenType::ComponentType(ComponentType::AnalogLut2),
            "loop_memory" => TokenType::ComponentType(ComponentType::LoopMemory),
            "typed_lut" => TokenType::ComponentType(ComponentType::TypedLut),
            "bool_lut" => TokenType::ComponentType(ComponentType::BoolLut),
            "adder" => TokenType::ComponentType(ComponentType::Adder),
            "contrib" => TokenType::Contrib,
            "port" => TokenType::Port,
            "table" => TokenType::Table,
            "delay" => TokenType::Delay,
            "inputs" => TokenType::Inputs,
            "sampled" => TokenType::Sampled,
            "staged" => TokenType::Staged,
            _ if AnalogFormula::from_name(&word).is_some() => {
                TokenType::AnalogFormula(AnalogFormula::from_name(&word).unwrap())
            }
            // Note Block Instruments
            "harp" => TokenType::Instrument(Instrument::Harp),
            "basedrum" => TokenType::Instrument(Instrument::Basedrum),
            "snare" => TokenType::Instrument(Instrument::Snare),
            "hat" => TokenType::Instrument(Instrument::Hat),
            "bass" => TokenType::Instrument(Instrument::Bass),
            "flute" => TokenType::Instrument(Instrument::Flute),
            "bell" => TokenType::Instrument(Instrument::Bell),
            "guitar" => TokenType::Instrument(Instrument::Guitar),
            "chime" => TokenType::Instrument(Instrument::Chime),
            "xylophone" => TokenType::Instrument(Instrument::Xylophone),
            "iron_xylophone" => TokenType::Instrument(Instrument::IronXylophone),
            "cow_bell" => TokenType::Instrument(Instrument::CowBell),
            "didgeridoo" => TokenType::Instrument(Instrument::Didgeridoo),
            "bit" => TokenType::Instrument(Instrument::Bit),
            "banjo" => TokenType::Instrument(Instrument::Banjo),
            "pling" => TokenType::Instrument(Instrument::Pling),
            // Bool
            "false" => TokenType::Bool(false),
            "true" => TokenType::Bool(true),
            // Comparator Mode
            "compare" => TokenType::ComparatorMode(ComparatorMode::Compare),
            "subtract" => TokenType::ComparatorMode(ComparatorMode::Subtract),
            _ => {
                return Err(RILParserError::new(
                    pos,
                    format!("unrecognized keyword: {}", word),
                ))
            }
        };
        self.tokens.push(Token::new(pos, ty));
        Ok(())
    }

    fn skip_line(&mut self) {
        for (_, c) in self.src_iter.by_ref() {
            if c == '\n' {
                break;
            }
        }
    }
}

pub struct RILTest {
    pub name: String,
    pub schematic_path: Option<String>,
    pub graph: CompileGraph,
    pub options: CompilerOptions,
}

#[derive(Default)]
pub struct RILModule {
    // The order of the globals are preserved so the test results can more easily be replaced
    pub globals: IndexMap<String, ast::Global>,
    pub test_args: Option<ast::TestArgs>,
}

impl RILModule {
    pub fn parse_from_string(src: &str) -> RILParserResult<Self> {
        if src.len() > 16 * 1024 * 1024 {
            return Err(RILParserError::new(0, "RIL input too large"));
        }
        let tokens = Lexer::lex(src)?;
        Parser::parse(tokens)
    }

    pub fn get_graph(&self, circuit: &ast::Circuit) -> CompileGraph {
        let mut graph = CompileGraph::default();
        let mut name_map = FxHashMap::default();
        for component in &circuit.components {
            let node_idx = graph.add_node(CompileNode {
                ty: component.node_ty.clone(),
                state: component.node_state.clone(),
                name: Some(component.name.clone()),
                block: Default::default(),
                is_input: component.node_ty.is_normally_input(),
                is_output: component.node_ty.is_normally_output(),
                annotations: Default::default(),
            });
            name_map.insert(component.name.clone(), node_idx);
        }
        for component in &circuit.components {
            let to = name_map[&component.name];
            for input in &component.inputs {
                let from = name_map[&input.value];
                graph.add_edge(from, to, input.link);
            }
        }
        for port in &circuit.ports {
            let idx = name_map[&port.component];
            let node = &mut graph[idx];
            if port.annotation.is_input {
                node.is_input = true;
            } else {
                node.is_output = true;
            }
            node.annotations.port = Some(port.annotation.clone());
        }
        graph
    }

    fn get_test(&self, name: &str, test: &ast::Test) -> RILTest {
        let (graph, schematic_path) = match self.globals.get(&test.input) {
            Some(ast::Global::Circuit(circuit)) => (self.get_graph(circuit), None),
            Some(ast::Global::Schematic(schematic)) => {
                (CompileGraph::default(), Some(schematic.path.clone()))
            }
            Some(_) => panic!("invalid test input"),
            None => panic!("could not find test input with name: {}", test.input),
        };
        let options = test
            .test_args
            .as_ref()
            .or(self.test_args.as_ref().map(|args| &args.args))
            .expect("could not determine test arguments")
            .clone();
        RILTest {
            name: name.to_owned(),
            graph,
            schematic_path,
            options,
        }
    }

    pub fn get_tests(&self) -> Vec<RILTest> {
        self.globals
            .iter()
            .filter_map(|(name, global)| match global {
                ast::Global::Test(test) => Some(self.get_test(name, test)),
                _ => None,
            })
            .collect()
    }

    pub fn compare_test_result(&self, name: &str, result: &CompileGraph) -> bool {
        let Some(ast::Global::Test(test)) = self.globals.get(name) else {
            panic!("could not find test: {}", name);
        };
        let ast::TestResult::Circuit(circuit) = &test.result else {
            todo!("non-circuit test result types")
        };

        let mut expected_map = FxHashMap::default();
        for (idx, component) in circuit.components.iter().enumerate() {
            expected_map.insert(&component.name, idx);
        }

        for node_idx in result.node_indices() {
            if !result.contains_node(node_idx) {
                continue;
            }
            let node = &result[node_idx];
            let name = node
                .name
                .clone()
                .unwrap_or_else(|| node_idx.index().to_string());
            let Some(expected_idx) = expected_map.get(&name) else {
                return false;
            };
            let expected = &circuit.components[*expected_idx];
            if expected.node_ty != node.ty || expected.node_state != node.state {
                return false;
            }
            let expected_port = circuit
                .ports
                .iter()
                .find(|port| port.component == expected.name)
                .map(|port| &port.annotation);
            if expected_port != node.annotations.port.as_ref() {
                return false;
            }
            // We do it this way instead of searching for matching edges because we need to be able to count duplicates.
            let mut remaining_inputs = expected.inputs.clone();
            for edge in result.edges(node_idx, Direction::Incoming) {
                let src = &result[edge.source()];
                let src_name = src
                    .name
                    .clone()
                    .unwrap_or_else(|| edge.source().index().to_string());
                let Some(pos) = remaining_inputs
                    .iter()
                    .position(|input| &input.link == edge.weight() && input.value == src_name)
                else {
                    return false;
                };
                remaining_inputs.remove(pos);
            }
            if !remaining_inputs.is_empty() {
                return false;
            }
            expected_map.remove(&name);
        }

        expected_map.is_empty()
    }

    pub fn update_test(&self, src: &mut StringReplacer, name: &str, new_result: &str) {
        let Some(ast::Global::Test(test)) = self.globals.get(name) else {
            panic!("could not find test: {}", name);
        };
        let ast::TestResult::Circuit(circuit) = &test.result else {
            todo!("non-circuit test result types")
        };
        src.replace_range(circuit.src_begin..circuit.src_end, new_result);
    }
}

struct Parser {
    module: RILModule,
    tokens: Peekable<vec::IntoIter<Token>>,
}

impl Parser {
    fn parse(tokens: Vec<Token>) -> RILParserResult<RILModule> {
        let mut parser = Parser {
            module: Default::default(),
            tokens: tokens.into_iter().peekable(),
        };

        loop {
            if parser.tokens.peek().is_none() {
                break;
            }

            let keyword_token = parser.expect_token(&[
                TokenType::Circuit,
                TokenType::BackendCircuit,
                TokenType::Test,
                TokenType::TestArgs,
            ])?;
            match keyword_token.ty {
                TokenType::Circuit => {
                    let circuit = parser.parse_circuit(keyword_token.pos)?;
                    parser
                        .module
                        .globals
                        .insert(circuit.name.clone(), ast::Global::Circuit(circuit));
                }
                TokenType::BackendCircuit => {
                    return Err(RILParserError::new(
                        keyword_token.pos,
                        "backend circuit parsing is not supported",
                    ));
                }
                TokenType::Test => parser.parse_test()?,
                TokenType::TestArgs => parser.parse_test_args()?,
                _ => unreachable!(),
            }
        }

        Ok(parser.module)
    }

    fn parse_circuit(&mut self, src_begin: usize) -> RILParserResult<ast::Circuit> {
        let name = self
            .expect_token_with(
                |token| matches!(token.ty, TokenType::GlobalValue(_)),
                &[TokenType::GlobalValue(Default::default())],
            )?
            .ty
            .unwrap_global_value();
        self.expect_token(&[TokenType::LeftCurlyBrace])?;

        let mut components = Vec::new();
        let mut ports = Vec::new();

        let src_end = loop {
            let value_or_brace = self.expect_token_with(
                |token| {
                    matches!(
                        token.ty,
                        TokenType::Value(_) | TokenType::Port | TokenType::RightCurlyBrace
                    )
                },
                &[
                    TokenType::Value(Default::default()),
                    TokenType::Port,
                    TokenType::RightCurlyBrace,
                ],
            )?;
            if value_or_brace.ty == TokenType::RightCurlyBrace {
                break value_or_brace.pos + 1;
            } else if value_or_brace.ty == TokenType::Port {
                ports.push(self.parse_port(value_or_brace.pos)?);
            } else {
                components.push(self.parse_component(value_or_brace)?);
            }
        };

        // Reject duplicate component names and inputs referring to
        // unknown components here, instead of panicking (or silently
        // rewiring) when the graph is built.
        let mut names = std::collections::HashSet::new();
        for component in &components {
            if !names.insert(component.name.as_str()) {
                return Err(RILParserError::new(
                    src_begin,
                    format!("duplicate component name: {}", component.name),
                ));
            }
        }
        for component in &components {
            for input in &component.inputs {
                if !names.contains(input.value.as_str()) {
                    return Err(RILParserError::new(
                        src_begin,
                        format!("unknown component in input list: {}", input.value),
                    ));
                }
            }
        }
        let mut port_components = std::collections::HashSet::new();
        let mut port_names = std::collections::HashSet::new();
        for port in &ports {
            if !names.contains(port.component.as_str())
                || !port_components.insert(port.component.as_str())
                || !port_names.insert(port.annotation.name.as_str())
            {
                return Err(RILParserError::new(
                    src_begin,
                    "port line refers to unknown/duplicate component or duplicate port name",
                ));
            }
        }

        Ok(ast::Circuit {
            name,
            components,
            ports,
            src_begin,
            src_end,
        })
    }

    fn parse_port(&mut self, pos: usize) -> RILParserResult<ast::Port> {
        let (_, component) = self.expect_string()?;
        let (_, direction) = self.expect_string()?;
        let is_input = match direction.as_str() {
            "in" => true,
            "out" => false,
            _ => return Err(RILParserError::new(pos, "port direction must be in/out")),
        };
        let (_, name) = self.expect_string()?;
        let (_, type_name) = self.expect_string()?;
        let (_, definition) = self.expect_string()?;
        let signal_type = SignalType::parse(&definition)
            .map_err(|err| RILParserError::new(pos, err.to_string()))?;
        if signal_type.name != type_name {
            return Err(RILParserError::new(
                pos,
                "port type name does not match its definition",
            ));
        }
        let (_, verified) = self.expect_string()?;
        let verified = match verified.as_str() {
            "verified" => Some(true),
            "unverified" => Some(false),
            "unknown" => None,
            _ => return Err(RILParserError::new(pos, "unknown port verified state")),
        };
        Ok(ast::Port {
            component,
            annotation: PortAnnotation {
                name,
                is_input,
                type_name,
                signal_type,
                verified,
            },
        })
    }

    fn parse_component(&mut self, value: Token) -> RILParserResult<ast::Component> {
        let name = value.ty.unwrap_value();
        self.expect_token(&[TokenType::Equals])?;
        let component_ty = self
            .expect_token_with(
                |token| matches!(token.ty, TokenType::ComponentType(_)),
                &[TokenType::ComponentType(ComponentType::Wire)],
            )?
            .ty
            .unwrap_component_ty();
        Ok(match component_ty {
            ComponentType::Repeater => {
                let (delay_token, delay) = self.expect_int()?;
                if !(1..=4).contains(&delay) {
                    return Err(RILParserError::new(
                        delay_token.pos,
                        "repeater delay out of range",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let (_, facing_diode) = self.expect_bool()?;
                self.expect_token(&[TokenType::Comma])?;
                let (_, locked) = self.expect_bool()?;
                self.expect_token(&[TokenType::Comma])?;
                let (_, powered) = self.expect_bool()?;
                self.expect_token(&[TokenType::Comma])?;
                let mut inputs = self.parse_input_list(LinkType::Default)?;
                self.expect_token(&[TokenType::Comma])?;
                inputs.append(&mut self.parse_input_list(LinkType::Side)?);
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::repeater(powered, locked),
                    node_ty: NodeType::Repeater {
                        delay: delay as u8,
                        facing_diode,
                    },
                }
            }
            ComponentType::Torch | ComponentType::Lamp | ComponentType::Trapdoor => {
                let (_, powered) = self.expect_bool()?;
                self.expect_token(&[TokenType::Comma])?;
                let inputs = self.parse_input_list(LinkType::Default)?;
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::simple(powered),
                    node_ty: component_ty.simple_node_type(),
                }
            }
            ComponentType::Comparator => {
                let mode = self
                    .expect_token_with(
                        |token| matches!(token.ty, TokenType::ComparatorMode(_)),
                        &[TokenType::ComparatorMode(ComparatorMode::Subtract)],
                    )?
                    .ty
                    .unwrap_comparator_mode();
                self.expect_token(&[TokenType::Comma])?;
                let far_input = self.parse_comparator_far_input()?;
                self.expect_token(&[TokenType::Comma])?;
                let (_, facing_diode) = self.expect_bool()?;
                self.expect_token(&[TokenType::Comma])?;
                let output_strength = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                let mut inputs = self.parse_input_list(LinkType::Default)?;
                self.expect_token(&[TokenType::Comma])?;
                inputs.append(&mut self.parse_input_list(LinkType::Side)?);

                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::comparator(output_strength > 0, output_strength),
                    node_ty: NodeType::Comparator {
                        mode,
                        far_input,
                        facing_diode,
                    },
                }
            }
            ComponentType::Button | ComponentType::Lever | ComponentType::PressurePlate => {
                let (_, powered) = self.expect_bool()?;
                ast::Component {
                    name,
                    inputs: Vec::new(),
                    node_state: NodeState::simple(powered),
                    node_ty: component_ty.simple_node_type(),
                }
            }
            ComponentType::Wire => {
                let ss = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                let inputs = self.parse_input_list(LinkType::Default)?;
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::ss(ss),
                    node_ty: component_ty.simple_node_type(),
                }
            }
            ComponentType::Constant => {
                let ss = self.expect_ss()?;
                ast::Component {
                    name,
                    inputs: Vec::new(),
                    node_state: NodeState::ss(ss),
                    node_ty: component_ty.simple_node_type(),
                }
            }
            ComponentType::NoteBlock => {
                let (note_token, note) = self.expect_int()?;
                if note > 24 {
                    return Err(RILParserError::new(
                        note_token.pos,
                        "note must be at most 24",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let instrument = self
                    .expect_token_with(
                        |token| matches!(token.ty, TokenType::Instrument(_)),
                        &[TokenType::Instrument(Instrument::Harp)],
                    )?
                    .ty
                    .unwrap_instrument();
                self.expect_token(&[TokenType::Comma])?;
                let inputs = self.parse_input_list(LinkType::Default)?;
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::simple(false),
                    node_ty: NodeType::NoteBlock {
                        instrument,
                        note: note as u8,
                    },
                }
            }
            ComponentType::AnalogLut1 => {
                let output_strength = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                let (delay, sampled) = if matches!(
                    self.tokens.peek().map(|token| &token.ty),
                    Some(TokenType::Delay)
                ) {
                    self.expect_token(&[TokenType::Delay])?;
                    let delay = self.expect_delay()?;
                    self.expect_token(&[TokenType::Comma])?;
                    let kind = self.expect_token(&[TokenType::Sampled, TokenType::Staged])?;
                    self.expect_token(&[TokenType::Comma])?;
                    (delay, kind.ty == TokenType::Sampled)
                } else {
                    (1, false)
                };
                let table = self.parse_ss_list::<16>()?;
                let mut stages = Vec::new();
                if sampled {
                    // No stages.
                } else if delay == 1
                    && stages.is_empty()
                    && !matches!(
                        self.tokens.peek().map(|token| &token.ty),
                        Some(TokenType::Comma)
                    )
                {
                    // Missing comma / stage list: a parse error, not
                    // a panic, on malformed input.
                    let token = self.expect_token(&[TokenType::Comma])?;
                    unreachable!("expect_token returned {token:?}")
                } else {
                    // Staged form (also the legacy form): either one
                    // bare contribution list, or per stage
                    // `base, decay, [contributions]`. The legacy form
                    // is a single list after the table.
                    for stage_index in 0..delay.max(1) {
                        self.expect_token(&[TokenType::Comma])?;
                        if delay == 1
                            && matches!(
                                self.tokens.peek().map(|token| &token.ty),
                                Some(TokenType::LeftBracket)
                            )
                        {
                            let contributions = self.parse_ss_list::<15>()?;
                            stages.push(Lut1Stage {
                                base: 0,
                                contributions,
                                decay: 0,
                            });
                        } else {
                            let _ = stage_index;
                            let base = self.expect_ss()?;
                            self.expect_token(&[TokenType::Comma])?;
                            let decay = self.expect_ss()?;
                            self.expect_token(&[TokenType::Comma])?;
                            let contributions = self.parse_ss_list::<15>()?;
                            stages.push(Lut1Stage {
                                base,
                                contributions,
                                decay,
                            });
                        }
                    }
                }
                let node_ty = NodeType::AnalogLut1 {
                    table,
                    stages,
                    delay,
                    sampled,
                };
                if !node_ty.lut_invariant_ok() {
                    return Err(RILParserError::new(
                        self.tokens.peek().map(|token| token.pos).unwrap_or(0),
                        "analog_lut1 table does not match its stages/delay",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let inputs = self.parse_input_list(LinkType::Default)?;
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::comparator(output_strength > 0, output_strength),
                    node_ty,
                }
            }
            ComponentType::AnalogLut2 => {
                let output_strength = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                let (delay, sampled) = if matches!(
                    self.tokens.peek().map(|token| &token.ty),
                    Some(TokenType::Delay)
                ) {
                    self.expect_token(&[TokenType::Delay])?;
                    let delay = self.expect_delay()?;
                    self.expect_token(&[TokenType::Comma])?;
                    let kind = self.expect_token(&[TokenType::Sampled, TokenType::Staged])?;
                    self.expect_token(&[TokenType::Comma])?;
                    (delay, kind.ty == TokenType::Sampled)
                } else {
                    (1, false)
                };
                // First stage (or the sampled function).
                let kind = self.expect_token_with(
                    |token| {
                        matches!(
                            token.ty,
                            TokenType::AnalogFormula(_)
                                | TokenType::Contrib
                                | TokenType::Table
                                | TokenType::Int(_)
                        )
                    },
                    &[TokenType::Contrib],
                )?;
                let (mut table, mut stages) = match kind.ty {
                    TokenType::AnalogFormula(formula) => (
                        formula.table(),
                        if sampled {
                            Vec::new()
                        } else {
                            vec![Lut2Stage::ThresholdBank(formula.table())]
                        },
                    ),
                    TokenType::Table => {
                        self.expect_token(&[TokenType::Comma])?;
                        let table = self.parse_ss_list::<256>()?;
                        (
                            Box::new(table),
                            if sampled {
                                Vec::new()
                            } else {
                                vec![Lut2Stage::ThresholdBank(Box::new(table))]
                            },
                        )
                    }
                    TokenType::Contrib => {
                        self.expect_token(&[TokenType::Comma])?;
                        let base = self.expect_ss()?;
                        self.expect_token(&[TokenType::Comma])?;
                        let contributions_a = self.parse_ss_list::<15>()?;
                        self.expect_token(&[TokenType::Comma])?;
                        let contributions_b = self.parse_ss_list::<15>()?;
                        let mut table = Box::new([0u8; 256]);
                        for a in 0..16 {
                            for b in 0..16 {
                                table[a * 16 + b] = base
                                    .max(contributions_a.iter().take(a).copied().max().unwrap_or(0))
                                    .max(
                                        contributions_b.iter().take(b).copied().max().unwrap_or(0),
                                    );
                            }
                        }
                        (
                            table,
                            if sampled {
                                Vec::new()
                            } else {
                                vec![Lut2Stage::Contributions {
                                    base,
                                    contributions_a,
                                    contributions_b,
                                }]
                            },
                        )
                    }
                    TokenType::Int(base) => {
                        // First stage is a one-input layer (dumped
                        // when a Lut2's first stage is Lut1): output
                        // depends on `a` only.
                        if base > 15 {
                            return Err(RILParserError::new(
                                kind.pos,
                                "signal strength must be at most 15",
                            ));
                        }
                        self.expect_token(&[TokenType::Comma])?;
                        let decay = self.expect_ss()?;
                        self.expect_token(&[TokenType::Comma])?;
                        let contributions = self.parse_ss_list::<15>()?;
                        let stage = Lut1Stage {
                            base: base as u8,
                            contributions,
                            decay,
                        };
                        let mut table = Box::new([0u8; 256]);
                        for a in 0..16 {
                            for b in 0..16 {
                                table[a * 16 + b] = stage.eval(a as u8);
                            }
                        }
                        (
                            table,
                            if sampled {
                                Vec::new()
                            } else {
                                vec![Lut2Stage::Lut1(stage)]
                            },
                        )
                    }
                    _ => unreachable!(),
                };
                // Further one-input stages, then compose the table.
                if !sampled {
                    for _ in 1..delay.max(1) {
                        self.expect_token(&[TokenType::Comma])?;
                        let base = self.expect_ss()?;
                        self.expect_token(&[TokenType::Comma])?;
                        let decay = self.expect_ss()?;
                        self.expect_token(&[TokenType::Comma])?;
                        let contributions = self.parse_ss_list::<15>()?;
                        let stage = Lut1Stage {
                            base,
                            contributions,
                            decay,
                        };
                        let stage_table = stage.table();
                        for entry in table.iter_mut() {
                            *entry = stage_table[entry.saturating_sub(decay) as usize];
                        }
                        stages.push(Lut2Stage::Lut1(stage));
                    }
                }
                let node_ty = NodeType::AnalogLut2 {
                    table,
                    stages,
                    delay,
                    sampled,
                };
                if !node_ty.lut_invariant_ok() {
                    return Err(RILParserError::new(
                        self.tokens.peek().map(|token| token.pos).unwrap_or(0),
                        "analog_lut2 table does not match its stages/delay",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let mut inputs = self.parse_input_list(LinkType::Default)?;
                self.expect_token(&[TokenType::Comma])?;
                inputs.append(&mut self.parse_input_list(LinkType::Side)?);
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::comparator(output_strength > 0, output_strength),
                    node_ty,
                }
            }
            ComponentType::TypedLut | ComponentType::BoolLut => {
                let legacy_bool = component_ty == ComponentType::BoolLut;
                let output_strength = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                self.expect_token(&[TokenType::Delay])?;
                let delay = self.expect_delay()?;
                self.expect_token(&[TokenType::Comma])?;
                let group = if legacy_bool {
                    0
                } else {
                    let (_, group) = self.expect_int()?;
                    self.expect_token(&[TokenType::Comma])?;
                    group
                };
                self.expect_token(&[TokenType::Inputs])?;
                let (inputs_token, input_count) = self.expect_int()?;
                if !(3..=8).contains(&input_count) {
                    return Err(RILParserError::new(
                        inputs_token.pos,
                        "typed_lut inputs must be between 3 and 8",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let (table, typed_inputs): (Box<[u8]>, Box<[TypedInput]>) = if legacy_bool {
                    // Legacy bool_lut: 64-entry table, Bool partitions.
                    let table = self.parse_ss_list::<64>()?;
                    let entries = 1usize << input_count;
                    (
                        table[..entries].to_vec().into_boxed_slice(),
                        vec![TypedInput::bool(); input_count as usize].into_boxed_slice(),
                    )
                } else {
                    let table = self.parse_ss_list_vec(4096)?;
                    let mut typed_inputs = Vec::new();
                    for _ in 0..input_count {
                        self.expect_token(&[TokenType::Comma])?;
                        let group_of = self.parse_ss_list::<16>()?;
                        let groups = group_of.iter().max().copied().unwrap_or(0) + 1;
                        let input = TypedInput { group_of, groups };
                        if !input.invariant_ok() {
                            return Err(RILParserError::new(
                                inputs_token.pos,
                                "typed_lut input partition is invalid",
                            ));
                        }
                        typed_inputs.push(input);
                    }
                    let entries = typed_inputs
                        .iter()
                        .try_fold(1usize, |acc, input| acc.checked_mul(input.groups as usize))
                        .unwrap_or(usize::MAX);
                    if entries != table.len() {
                        return Err(RILParserError::new(
                            inputs_token.pos,
                            "typed_lut table size does not match input partitions",
                        ));
                    }
                    (table.into_boxed_slice(), typed_inputs.into_boxed_slice())
                };
                self.expect_token(&[TokenType::Comma])?;
                let mut inputs = self.parse_input_list(LinkType::Default)?;
                // Grouped outputs other than the first carry no
                // input links (shared boundary state).
                if !(inputs.is_empty() || inputs.len() == input_count as usize)
                    || inputs.iter().any(|input| input.link.ss != 0)
                {
                    return Err(RILParserError::new(
                        inputs_token.pos,
                        "typed_lut input list must match the input count with weight 0",
                    ));
                }
                for (slot, input) in inputs.iter_mut().enumerate() {
                    input.link = CompileLink::typed_input(slot as u8);
                }
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::comparator(output_strength > 0, output_strength),
                    node_ty: NodeType::TypedLut {
                        table,
                        inputs: typed_inputs,
                        delay,
                        group,
                    },
                }
            }
            ComponentType::Adder => {
                let output_strength = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                let (width_token, width) = self.expect_int()?;
                if !(1..=16).contains(&width) {
                    return Err(RILParserError::new(
                        width_token.pos,
                        "adder width must be between 1 and 16",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let (mode_token, mode_code) = self.expect_int()?;
                let Some(mode) = crate::compile_graph::AdderMode::from_code(mode_code) else {
                    return Err(RILParserError::new(mode_token.pos, "adder mode invalid"));
                };
                self.expect_token(&[TokenType::Comma])?;
                let (bit_token, output_bit) = self.expect_int()?;
                if output_bit > width {
                    return Err(RILParserError::new(
                        bit_token.pos,
                        "adder output bit out of range",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let (_, group) = self.expect_int()?;
                self.expect_token(&[TokenType::Comma])?;
                self.expect_token(&[TokenType::LeftBracket])?;
                let mut input_delays: Vec<u8> = Vec::new();
                loop {
                    if input_delays.len() >= 33 {
                        return Err(RILParserError::new(
                            self.tokens.peek().map(|token| token.pos).unwrap_or(0),
                            "adder delay list too large",
                        ));
                    }
                    let (token, value) = self.expect_int()?;
                    if !(1..=255).contains(&value) {
                        return Err(RILParserError::new(
                            token.pos,
                            "adder input delay must be between 1 and 255",
                        ));
                    }
                    input_delays.push(value as u8);
                    let comma_or_bracket =
                        self.expect_token(&[TokenType::Comma, TokenType::RightBracket])?;
                    if comma_or_bracket.ty == TokenType::RightBracket {
                        break;
                    }
                }
                if input_delays.len() != 2 * width as usize + 1 {
                    return Err(RILParserError::new(
                        width_token.pos,
                        "adder delay list must have 2*width+1 entries",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                let mut inputs = self.parse_input_list(LinkType::Default)?;
                // Only the bit-0 output carries the typed input
                // links; sibling outputs have an empty list.
                if !(inputs.is_empty() || inputs.len() == input_delays.len())
                    || inputs.iter().any(|input| input.link.ss != 0)
                {
                    return Err(RILParserError::new(
                        width_token.pos,
                        "adder input list must match the slot count with weight 0",
                    ));
                }
                for (slot, input) in inputs.iter_mut().enumerate() {
                    input.link = CompileLink::typed_input(slot as u8);
                }
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::comparator(output_strength > 0, output_strength),
                    node_ty: NodeType::Adder {
                        width: width as u8,
                        mode,
                        output_bit: output_bit as u8,
                        group,
                        input_delays: input_delays.into_boxed_slice(),
                    },
                }
            }
            ComponentType::LoopMemory => {
                let output_strength = self.expect_ss()?;
                self.expect_token(&[TokenType::Comma])?;
                let (offset_token, offset) = self.expect_int()?;
                if offset > 65_535 {
                    return Err(RILParserError::new(
                        offset_token.pos,
                        "loop memory offset too large",
                    ));
                }
                self.expect_token(&[TokenType::Comma])?;
                self.expect_token(&[TokenType::LeftBracket])?;
                let mut slots = Vec::new();
                loop {
                    if slots.len() >= 65_536 {
                        return Err(RILParserError::new(
                            self.tokens.peek().map(|token| token.pos).unwrap_or(0),
                            "loop memory period too large",
                        ));
                    }
                    let (token, value) = self.expect_int()?;
                    if value > 15 {
                        return Err(RILParserError::new(
                            token.pos,
                            "loop memory slot strength must be at most 15",
                        ));
                    }
                    slots.push(value as u8);
                    let comma_or_bracket =
                        self.expect_token(&[TokenType::Comma, TokenType::RightBracket])?;
                    if comma_or_bracket.ty == TokenType::RightBracket {
                        break;
                    }
                }
                // Legacy form ends here: boolean slots, identity
                // transform, group 0, read port. New form continues
                // with transform, group, write offset, inputs.
                let (
                    slots,
                    transform,
                    group,
                    write_offset,
                    write_mode,
                    write_pulse_extends,
                    read_normal_priority,
                    invert_period,
                    inputs,
                ) = if matches!(
                    self.tokens.peek().map(|token| &token.ty),
                    Some(TokenType::Comma)
                ) {
                    self.expect_token(&[TokenType::Comma])?;
                    let transform = self.parse_ss_list::<16>()?;
                    self.expect_token(&[TokenType::Comma])?;
                    let (_, group) = self.expect_int()?;
                    self.expect_token(&[TokenType::Comma])?;
                    let write_offset = if matches!(
                        self.tokens.peek().map(|token| &token.ty),
                        Some(TokenType::None)
                    ) {
                        self.expect_token(&[TokenType::None])?;
                        None
                    } else {
                        let (token, write_offset) = self.expect_int()?;
                        Some(u16::try_from(write_offset).map_err(|_| {
                            RILParserError::new(token.pos, "loop memory write offset too large")
                        })?)
                    };
                    self.expect_token(&[TokenType::Comma])?;
                    // Optional write mode code before the input
                    // list (older dumps go straight to `[`).
                    let (write_mode, write_pulse_extends, read_normal_priority, invert_period) = if matches!(
                        self.tokens.peek().map(|token| &token.ty),
                        Some(TokenType::Int(_))
                    ) {
                        let (token, code) = self.expect_int()?;
                        let mode = LoopWriteMode::from_code(code % 8).ok_or_else(|| {
                            RILParserError::new(token.pos, "unknown loop write mode code")
                        })?;
                        if code >= 64 {
                            return Err(RILParserError::new(
                                token.pos,
                                "unknown loop write mode code",
                            ));
                        }
                        self.expect_token(&[TokenType::Comma])?;
                        (
                            mode,
                            code & 8 != 0,
                            code & 16 != 0,
                            if code & 32 != 0 {
                                (slots.len() / 2) as u16
                            } else {
                                0
                            },
                        )
                    } else {
                        (LoopWriteMode::Or, false, false, 0)
                    };
                    let link_ty = if write_mode == LoopWriteMode::Subtract {
                        LinkType::Side
                    } else {
                        LinkType::Default
                    };
                    let inputs = self.parse_input_list(link_ty)?;
                    (
                        slots,
                        transform,
                        group,
                        write_offset,
                        write_mode,
                        write_pulse_extends,
                        read_normal_priority,
                        invert_period,
                        inputs,
                    )
                } else {
                    (
                        slots
                            .into_iter()
                            .map(|value| if value > 0 { 15 } else { 0 })
                            .collect(),
                        core::array::from_fn(|x| x as u8),
                        0,
                        None,
                        LoopWriteMode::Or,
                        false,
                        false,
                        0,
                        Vec::new(),
                    )
                };
                ast::Component {
                    name,
                    inputs,
                    node_state: NodeState::comparator(output_strength > 0, output_strength),
                    node_ty: NodeType::LoopMemory {
                        slots: slots.into_boxed_slice(),
                        offset: offset as u16,
                        group,
                        write_offset,
                        transform,
                        write_mode,
                        write_pulse_extends,
                        read_normal_priority,
                        invert_period,
                    },
                }
            }
        })
    }

    fn parse_ss_list<const N: usize>(&mut self) -> RILParserResult<[u8; N]> {
        self.expect_token(&[TokenType::LeftBracket])?;
        let mut list = [0u8; N];
        for (i, entry) in list.iter_mut().enumerate() {
            if i != 0 {
                self.expect_token(&[TokenType::Comma])?;
            }
            let (token, value) = self.expect_int()?;
            if value > 15 {
                return Err(RILParserError::new(
                    token.pos,
                    "analog_lut1 entry out of range",
                ));
            }
            *entry = value as u8;
        }
        self.expect_token(&[TokenType::RightBracket])?;
        Ok(list)
    }

    fn parse_ss_list_vec(&mut self, max_len: usize) -> RILParserResult<Vec<u8>> {
        self.expect_token(&[TokenType::LeftBracket])?;
        let mut list = Vec::new();
        loop {
            if list.len() >= max_len {
                return Err(RILParserError::new(
                    self.tokens.peek().map(|token| token.pos).unwrap_or(0),
                    "list too large",
                ));
            }
            let (token, value) = self.expect_int()?;
            if value > 15 {
                return Err(RILParserError::new(token.pos, "entry out of range"));
            }
            list.push(value as u8);
            let comma_or_bracket =
                self.expect_token(&[TokenType::Comma, TokenType::RightBracket])?;
            if comma_or_bracket.ty == TokenType::RightBracket {
                break;
            }
        }
        Ok(list)
    }

    fn parse_comparator_far_input(&mut self) -> RILParserResult<Option<u8>> {
        let token = self.expect_token_with(
            |token| matches!(token.ty, TokenType::Int(_) | TokenType::None),
            &[TokenType::Int(0), TokenType::None],
        )?;
        if token.ty == TokenType::None {
            Ok(None)
        } else {
            let value = token.ty.unwrap_int();
            if value > 15 {
                return Err(RILParserError::new(
                    token.pos,
                    "far input strength must be at most 15",
                ));
            }
            Ok(Some(value as u8))
        }
    }

    fn parse_test(&mut self) -> RILParserResult<()> {
        self.expect_token(&[TokenType::LeftParens])?;
        let input = self
            .expect_token_with(
                |token| matches!(token.ty, TokenType::GlobalValue(_)),
                &[TokenType::GlobalValue(String::new())],
            )?
            .ty
            .unwrap_global_value();
        let parens_or_comma = self.expect_token(&[TokenType::RightParens, TokenType::Comma])?;
        let test_args = match parens_or_comma.ty {
            TokenType::RightParens => None,
            TokenType::Comma => {
                let (_, args) = self.expect_string()?;
                self.expect_token(&[TokenType::RightParens])?;
                Some(CompilerOptions::parse_trusted(&args))
            }
            _ => unreachable!(),
        };

        let result_ty = self.expect_token(&[TokenType::Circuit, TokenType::BackendCircuit])?;
        let (name, result) = match result_ty.ty {
            TokenType::Circuit => {
                let circuit = self.parse_circuit(result_ty.pos)?;
                (circuit.name.clone(), ast::TestResult::Circuit(circuit))
            }
            TokenType::BackendCircuit => {
                return Err(RILParserError::new(
                    result_ty.pos,
                    "backend circuit parsing is not supported",
                ));
            }
            _ => unreachable!(),
        };

        self.module.globals.insert(
            name,
            ast::Global::Test(ast::Test {
                input,
                result,
                test_args,
            }),
        );

        Ok(())
    }

    fn parse_test_args(&mut self) -> RILParserResult<()> {
        let (_, args) = self.expect_string()?;
        let args = CompilerOptions::parse_trusted(&args);
        self.module.test_args = Some(ast::TestArgs { args });
        Ok(())
    }

    fn parse_input(
        &mut self,
        ty: LinkType,
        value_token: Token,
        inputs: &mut Vec<ast::Input>,
    ) -> RILParserResult<()> {
        let value = value_token.ty.unwrap_value();
        self.expect_token(&[TokenType::Colon])?;
        let (ss_token, ss) = self.expect_int()?;
        if ss > 14 {
            return Err(RILParserError::new(
                ss_token.pos,
                "link weight must be at most 14",
            ));
        }
        let link = CompileLink::new(ty, ss as u8);
        inputs.push(ast::Input { link, value });
        Ok(())
    }

    fn parse_input_list(&mut self, ty: LinkType) -> RILParserResult<Vec<ast::Input>> {
        self.expect_token(&[TokenType::LeftBracket])?;

        let mut inputs = Vec::new();

        let value_or_bracket = self.expect_token_with(
            |token| matches!(token.ty, TokenType::Value(_) | TokenType::RightBracket),
            &[
                TokenType::Value(Default::default()),
                TokenType::RightBracket,
            ],
        )?;

        if value_or_bracket.ty == TokenType::RightBracket {
            return Ok(inputs);
        } else {
            self.parse_input(ty, value_or_bracket, &mut inputs)?;
        }

        loop {
            let comma_or_bracket =
                self.expect_token(&[TokenType::Comma, TokenType::RightBracket])?;
            if comma_or_bracket.ty == TokenType::RightBracket {
                break;
            } else {
                let value_token = self.expect_token_with(
                    |token| matches!(token.ty, TokenType::Value(_)),
                    &[TokenType::Value(Default::default())],
                )?;
                self.parse_input(ty, value_token, &mut inputs)?;
            }
        }

        Ok(inputs)
    }

    fn expect_int(&mut self) -> RILParserResult<(Token, u32)> {
        let token = self.expect_token_with(
            |token| matches!(token.ty, TokenType::Int(_)),
            &[TokenType::Int(0)],
        )?;
        let val = token.ty.unwrap_int();
        Ok((token, val))
    }

    /// An integer that must be a signal strength (0..=15).
    fn expect_ss(&mut self) -> RILParserResult<u8> {
        let (token, value) = self.expect_int()?;
        if value > 15 {
            return Err(RILParserError::new(
                token.pos,
                "signal strength must be at most 15",
            ));
        }
        Ok(value as u8)
    }

    /// An integer that must be a delay (1..=255).
    fn expect_delay(&mut self) -> RILParserResult<u8> {
        let (token, value) = self.expect_int()?;
        if value == 0 || value > 255 {
            return Err(RILParserError::new(
                token.pos,
                "delay must be between 1 and 255",
            ));
        }
        Ok(value as u8)
    }

    fn expect_bool(&mut self) -> RILParserResult<(Token, bool)> {
        let token = self.expect_token_with(
            |token| matches!(token.ty, TokenType::Bool(_)),
            &[TokenType::Bool(false)],
        )?;
        let val = token.ty.unwrap_bool();
        Ok((token, val))
    }

    fn expect_string(&mut self) -> RILParserResult<(Token, String)> {
        let token = self.expect_token_with(
            |token| matches!(token.ty, TokenType::String(_)),
            &[TokenType::String(String::new())],
        )?;
        let val = token.ty.clone().unwrap_string();
        Ok((token, val))
    }

    /// Consume one token of any type. The `expected` parameter is only used to create the error message.
    fn expect_any_token(&mut self, expected: &[TokenType]) -> RILParserResult<Token> {
        if let Some(token) = self.tokens.next() {
            Ok(token)
        } else {
            // TODO: Get position of end of file
            Err(RILParserError::new_expected(
                0,
                "reached end of file",
                expected,
            ))
        }
    }

    fn expect_token(&mut self, valid_types: &[TokenType]) -> RILParserResult<Token> {
        let token = self.expect_any_token(valid_types)?;
        if valid_types.contains(&token.ty) {
            Ok(token)
        } else {
            Err(RILParserError::new_expected(
                token.pos,
                format!("found {}", token.ty.friendy_name()),
                valid_types,
            ))
        }
    }

    fn expect_token_with(
        &mut self,
        matcher: fn(&Token) -> bool,
        valid_types: &[TokenType],
    ) -> RILParserResult<Token> {
        let token = self.expect_any_token(valid_types)?;
        if matcher(&token) {
            Ok(token)
        } else {
            Err(RILParserError::new_expected(
                token.pos,
                format!("found {}", token.ty.friendy_name()),
                valid_types,
            ))
        }
    }
}

pub mod ast {
    use crate::{
        compile_graph::{CompileLink, NodeState, NodeType, PortAnnotation},
        CompilerOptions,
    };

    pub enum Global {
        Circuit(Circuit),
        BackendCircuit(BackendCircuit),
        Test(Test),
        Schematic(Schematic),
    }

    pub struct Schematic {
        pub name: String,
        pub path: String,
    }

    pub struct Circuit {
        pub name: String,
        pub components: Vec<Component>,
        pub ports: Vec<Port>,
        pub src_begin: usize,
        pub src_end: usize,
    }

    pub struct Port {
        pub component: String,
        pub annotation: PortAnnotation,
    }

    pub struct BackendCircuit {
        pub name: String,
        pub backend: String,
        // TODO
    }

    pub enum TestResult {
        Circuit(Circuit),
        BackendCircuit,
    }

    pub struct Test {
        pub input: String,
        pub test_args: Option<CompilerOptions>,
        pub result: TestResult,
    }

    pub struct TestArgs {
        pub args: CompilerOptions,
    }

    #[derive(Clone, PartialEq)]
    pub struct Input {
        pub link: CompileLink,
        pub value: String,
    }

    pub struct Component {
        pub name: String,
        pub node_ty: NodeType,
        pub node_state: NodeState,
        pub inputs: Vec<Input>,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lexer_comparator() {
        use TokenType::*;
        let src = r"
            circuit {
              %comp = comparator subtract, none, false, 0, [%10:2, %11:1], [%10:4, %11:1]  # Loc: (126, 8, 118)
            }
        ";
        let actual_tokens = Lexer::lex(src).unwrap();
        let expected_tokens = &[
            Token::new(13, Circuit),
            Token::new(21, LeftCurlyBrace),
            Token::new(37, Value("comp".to_owned())),
            Token::new(43, Equals),
            Token::new(45, ComponentType(super::ComponentType::Comparator)),
            Token::new(56, ComparatorMode(super::ComparatorMode::Subtract)),
            Token::new(64, Comma),
            Token::new(66, None),
            Token::new(70, Comma),
            Token::new(72, Bool(false)),
            Token::new(77, Comma),
            Token::new(79, Int(0)),
            Token::new(80, Comma),
            Token::new(82, LeftBracket),
            Token::new(83, Value("10".to_owned())),
            Token::new(86, Colon),
            Token::new(87, Int(2)),
            Token::new(88, Comma),
            Token::new(90, Value("11".to_owned())),
            Token::new(93, Colon),
            Token::new(94, Int(1)),
            Token::new(95, RightBracket),
            Token::new(96, Comma),
            Token::new(98, LeftBracket),
            Token::new(99, Value("10".to_owned())),
            Token::new(102, Colon),
            Token::new(103, Int(4)),
            Token::new(104, Comma),
            Token::new(106, Value("11".to_owned())),
            Token::new(109, Colon),
            Token::new(110, Int(1)),
            Token::new(111, RightBracket),
            Token::new(147, RightCurlyBrace),
        ];
        assert_eq!(&actual_tokens, expected_tokens);
    }
    #[test]
    fn malformed_ril_errors_instead_of_panicking() {
        // Missing comma after an AnalogLut1 table.
        let src = "circuit { %0 = analog_lut1 0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] [] }";
        assert!(RILModule::parse_from_string(src).is_err());
        // Huge integer literal.
        let src = "circuit { %0 = analog_lut1 99999999999999999999999, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [] }";
        assert!(RILModule::parse_from_string(src).is_err());
        // Out-of-range strength.
        let src = "circuit { %0 = loop_memory 16, 0, [0, 0, 0] }";
        assert!(RILModule::parse_from_string(src).is_err());
        // Strengths that used to slip through as u8 casts and reach
        // unchecked backend indexing (wire/constant/far_input/link).
        for src in [
            "circuit { %0 = wire 200, [] }",
            "circuit { %0 = constant 300 }",
            "circuit { %0 = comparator compare, 255, false, 0, [], [] }",
            "circuit { %0 = comparator compare, 16, false, 0, [], [] }",
            "circuit { %1 = lever false %0 = lamp false, [%1:15] }",
            "circuit { %1 = lever false %0 = lamp false, [%1:200] }",
            "circuit { %0 = note_block 25, harp, [] }",
            // Unknown input reference and duplicate names used to
            // panic / silently rewire in get_graph.
            "circuit { %0 = lamp false, [%missing:0] }",
            "circuit { %0 = lever false %0 = lever true }",
            // Table/stage inconsistency: runtime would trust the
            // stages, analysis the table.
            "circuit { %1 = lever false %0 = analog_lut1 0, [0, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [%1:0] }",
        ] {
            assert!(
                RILModule::parse_from_string(src).is_err(),
                "should reject: {src}"
            );
        }
    }

    #[test]
    fn lut2_first_stage_lut1_and_sampled_contrib_round_trip() {
        // First-stage Lut1 (dumped form) parses back; sampled
        // contrib drops its stage instead of carrying a dead one.
        let src = "circuit @test { %1 = lever false %2 = lever false %0 = analog_lut2 0, 3, 0, [8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0], [%1:0], [%2:0] }";
        let module = RILModule::parse_from_string(src).unwrap();
        let (_, global) = module.globals.iter().next().unwrap();
        let crate::ril::ast::Global::Circuit(circuit) = global else {
            panic!("expected circuit");
        };
        let graph = module.get_graph(circuit);
        let mut dumped = String::new();
        dump_graph(&mut dumped, &graph, "test").unwrap();
        RILModule::parse_from_string(&dumped).unwrap();

        let zeros = "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]";
        let src = format!(
            "circuit @test {{ %1 = lever false %2 = lever false %0 = analog_lut2 0, delay 2, sampled, contrib, 0, {zeros}, {zeros}, [%1:0], [%2:0] }}"
        );
        let module = RILModule::parse_from_string(&src).unwrap();
        let (_, global) = module.globals.iter().next().unwrap();
        let crate::ril::ast::Global::Circuit(circuit) = global else {
            panic!("expected circuit");
        };
        let graph = module.get_graph(circuit);
        for node in graph.all_node_weights() {
            assert!(node.ty.lut_invariant_ok());
        }
        let mut dumped = String::new();
        dump_graph(&mut dumped, &graph, "test").unwrap();
        RILModule::parse_from_string(&dumped).unwrap();
    }

    #[test]
    fn port_annotations_round_trip_with_custom_type() {
        let src = r#"circuit @test { %a = lever false %y = lamp false, [%a:0] port "a" "in" "a" "4NumSys" "4NumSys := [0:3] | [4:7] | [8:11] | [12:15]" "unknown" port "y" "out" "y" "Bool" "Bool := [0] | [1:15]" "verified" }"#;
        let module = RILModule::parse_from_string(src).unwrap();
        let (_, global) = module.globals.iter().next().unwrap();
        let crate::ril::ast::Global::Circuit(circuit) = global else {
            panic!("expected circuit");
        };
        let graph = module.get_graph(circuit);
        let mut dumped = String::new();
        dump_graph(&mut dumped, &graph, "test").unwrap();
        let module = RILModule::parse_from_string(&dumped).unwrap();
        let (_, global) = module.globals.iter().next().unwrap();
        let crate::ril::ast::Global::Circuit(circuit) = global else {
            panic!("expected circuit");
        };
        let graph = module.get_graph(circuit);
        let ports: Vec<_> = graph
            .all_node_weights()
            .filter_map(|node| node.annotations.port.as_ref())
            .collect();
        assert_eq!(ports.len(), 2);
        assert!(ports.iter().any(|port| port.type_name == "4NumSys"
            && port.signal_type.groups.len() == 4
            && port.is_input));
        assert!(ports
            .iter()
            .any(|port| port.name == "y" && port.verified == Some(true)));
    }

    #[test]
    fn loop_memory_write_mode_round_trips() {
        // Mode code 4 (Subtract) + 16 (normal priority).
        let src = "circuit @test { %1 = lever false %0 = loop_memory 11, 0, [11, 11, 11, 11], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 7, 0, 20, [%1:0] }";
        let module = RILModule::parse_from_string(src).unwrap();
        let (_, global) = module.globals.iter().next().unwrap();
        let crate::ril::ast::Global::Circuit(circuit) = global else {
            panic!("expected circuit");
        };
        let graph = module.get_graph(circuit);
        let mut dumped = String::new();
        dump_graph(&mut dumped, &graph, "test").unwrap();
        assert!(dumped.contains(", 20,"), "dumped: {dumped}");
        // And the dump parses again.
        RILModule::parse_from_string(&format!("circuit @test {{ {} }}", {
            // Strip the outer circuit wrapper from the dump.
            let inner = dumped
                .trim()
                .strip_prefix("circuit @test {")
                .unwrap()
                .strip_suffix('}')
                .unwrap();
            inner.to_owned()
        }))
        .unwrap();
    }
    #[test]
    fn random_malformed_ril_never_panics() {
        // Deterministic xorshift over RIL-ish fragments: parse
        // must return Ok or Err, never panic (player/schematic
        // reachable paths feed this parser).
        let fragments = [
            "circuit",
            "{",
            "}",
            "%0",
            "=",
            "analog_lut1",
            "loop_memory",
            "typed_lut",
            "[",
            "]",
            ",",
            "999999999999",
            "port",
            "in:a:Bool",
            "\"str\"",
            "@test",
            "comparator",
            "subtract",
            "none",
            "true",
            "delay",
            "sampled",
            "staged",
            "contrib",
            "table",
            "inputs",
            ":",
            "(",
            ")",
            "note_block",
            "harp",
            "lever",
            "lamp",
            "#x\n",
        ];
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            let len = (next() % 24) as usize;
            let mut src = String::new();
            for _ in 0..len {
                src.push_str(fragments[(next() as usize) % fragments.len()]);
                src.push(' ');
            }
            let _ = RILModule::parse_from_string(&src);
        }
    }
}
